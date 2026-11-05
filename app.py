from pathlib import Path

import pandas as pd
import streamlit as st


# 设置网页
st.set_page_config(
    page_title="Customer Behavior Analysis",
    layout="wide"
)

st.title("Customer Behavior Analysis")
st.write(
    "Analyze customer spending, purchase frequency, "
    "popular products, and monthly sales trends."
)


@st.cache_data
def load_and_clean_data(excel_path, file_modified_time):
    # Excel 文件更新后，file_modified_time 会让缓存重新加载
    data = pd.read_excel(
        excel_path,
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "CustomerID": "string"
        }
    )

    report = [
        {"Step": "Original records", "Records": len(data)}
    ]

    # 1. 统一文本格式
    text_columns = [
        "InvoiceNo",
        "StockCode",
        "CustomerID",
        "Description",
        "Country"
    ]

    for column in text_columns:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    # 例如：17850.0 转为 17850
    data["CustomerID"] = data["CustomerID"].str.replace(
        r"\.0$", "", regex=True
    )

    # 2. 转换日期和数值格式
    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce"
    )

    for column in ["Quantity", "UnitPrice"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        # 将无穷大等无效数值转为缺失值
        data[column] = data[column].replace(
            [float("inf"), float("-inf")],
            float("nan")
        )

    # 3. 删除关键字段缺失的记录
    # 本项目仅分析有顾客编号的购买记录
    required_columns = [
        "InvoiceNo",
        "StockCode",
        "CustomerID",
        "InvoiceDate",
        "Quantity",
        "UnitPrice"
    ]

    before = len(data)

    data = data.dropna(
        subset=required_columns
    ).copy()

    report.append({
        "Step": "Removed missing/invalid required fields",
        "Records": before - len(data)
    })

    # 4. 删除完全重复的记录
    before = len(data)

    data = data.drop_duplicates().copy()

    report.append({
        "Step": "Removed exact duplicates",
        "Records": before - len(data)
    })

    # 5. 删除取消交易：发票编号以 C 开头
    before = len(data)

    cancelled = (
        data["InvoiceNo"]
        .str.upper()
        .str.startswith("C", na=False)
    )

    data = data.loc[~cancelled].copy()

    report.append({
        "Step": "Removed cancelled transactions",
        "Records": before - len(data)
    })

    # 6. 删除数量或单价小于等于 0 的记录
    before = len(data)

    data = data.loc[
        (data["Quantity"] > 0)
        & (data["UnitPrice"] > 0)
    ].copy()

    report.append({
        "Step": "Removed non-positive quantity or price",
        "Records": before - len(data)
    })

    # 7. 补充非关键字段的缺失值
    # 商品名称缺失时用商品编号代替
    data["Description"] = data["Description"].fillna(
        data["StockCode"]
    )

    data["Country"] = data["Country"].fillna("Unknown")

    # 8. 计算每条商品明细的消费金额
    data["TotalAmount"] = (
        data["Quantity"] * data["UnitPrice"]
    ).round(2)

    data = data.sort_values(
        "InvoiceDate"
    ).reset_index(drop=True)

    report.append({
        "Step": "Cleaned records",
        "Records": len(data)
    })

    return data, pd.DataFrame(report)


# 查找同文件夹中的数据文件
file_path = Path(__file__).parent / "Online Retail.xlsx"

if not file_path.exists():
    st.error(
        "Cannot find Online Retail.xlsx. "
        "Please put it in the same folder as this Python file."
    )
    st.stop()


# 加载并清洗数据
try:
    df, cleaning_report = load_and_clean_data(
        str(file_path),
        file_path.stat().st_mtime_ns
    )
except Exception as error:
    st.error(f"Failed to load the dataset: {error}")
    st.stop()

if df.empty:
    st.error("No valid purchase records remain after cleaning.")
    st.stop()


# 数据清洗报告
with st.expander("Data cleaning summary"):
    st.dataframe(
        cleaning_report,
        hide_index=True
    )

    st.caption(
        "Records without customer IDs, cancelled transactions, "
        "and non-positive quantities or prices are excluded. "
        "Exact duplicate rows are treated as duplicate entries."
    )


st.caption(
    "All results use the full cleaned dataset. "
    "Amounts are in British pounds (£) and exclude return adjustments."
)


# 总体统计
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total purchase amount",
    f"£{df['TotalAmount'].sum():,.2f}"
)

col2.metric(
    "Total orders",
    f"{df['InvoiceNo'].nunique():,}"
)

col3.metric(
    "Total customers",
    f"{df['CustomerID'].nunique():,}"
)

col4.metric(
    "Product records",
    f"{len(df):,}"
)


# 四个展示页面
customer_tab, product_tab, trend_tab, data_tab = st.tabs([
    "Customer Analysis",
    "Popular Products",
    "Monthly Sales",
    "Transaction Records"
])


# 一、顾客消费金额与购买次数
with customer_tab:
    st.subheader("Customer purchase summary")

    customer_summary = (
        df.groupby("CustomerID")
        .agg(
            TotalSpending=("TotalAmount", "sum"),
            PurchaseCount=("InvoiceNo", "nunique"),
            TotalQuantity=("Quantity", "sum")
        )
        .reset_index()
    )

    customer_summary["TotalSpending"] = (
        customer_summary["TotalSpending"].round(2)
    )

    customer_summary = customer_summary.sort_values(
        "TotalSpending",
        ascending=False
    )

    st.dataframe(
        customer_summary,
        hide_index=True
    )

    st.caption(
        "TotalSpending: total purchase amount (£). "
        "PurchaseCount: number of distinct invoices. "
        "TotalQuantity: total units purchased."
    )

    st.write("Top 10 customers by purchase amount (£)")

    top_customers = customer_summary.head(10).copy()

    # 添加前缀，让图表将顾客编号识别为类别
    top_customers["Customer"] = (
        "Customer " + top_customers["CustomerID"]
    )

    st.bar_chart(
        top_customers.set_index("Customer")["TotalSpending"]
    )


# 二、热门商品
with product_tab:
    st.subheader("Top 10 products by quantity sold")

    product_summary = (
        df.groupby("StockCode")
        .agg(
            Description=("Description", "first"),
            QuantitySold=("Quantity", "sum"),
            PurchaseAmount=("TotalAmount", "sum"),
            OrderCount=("InvoiceNo", "nunique")
        )
        .reset_index()
        .sort_values(
            "QuantitySold",
            ascending=False
        )
    )

    product_summary["PurchaseAmount"] = (
        product_summary["PurchaseAmount"].round(2)
    )

    top_products = product_summary.head(10).copy()

    st.dataframe(
        top_products,
        hide_index=True
    )

    top_products["Product"] = (
        top_products["StockCode"]
        + " - "
        + top_products["Description"]
    )

    st.bar_chart(
        top_products.set_index("Product")["QuantitySold"]
    )

    st.caption(
        "Products are ranked by total units sold. "
        "PurchaseAmount is measured in British pounds (£)."
    )


# 三、月度销售趋势
with trend_tab:
    st.subheader("Monthly purchase sales (£)")

    monthly_sales = (
        df.set_index("InvoiceDate")["TotalAmount"]
        .resample("MS")
        .sum()
        .round(2)
    )

    monthly_sales.index.name = "Month"
    monthly_sales.name = "PurchaseAmount"

    st.line_chart(monthly_sales)

    monthly_table = monthly_sales.reset_index()

    monthly_table["Month"] = (
        monthly_table["Month"].dt.strftime("%Y-%m")
    )

    st.dataframe(
        monthly_table,
        hide_index=True
    )

    st.caption(
        "December 2011 contains data only through December 9. "
        "Its total should not be directly compared with full months."
    )


# 四、全部清洗后的交易记录
with data_tab:
    st.subheader("Cleaned transaction records")
    st.write(f"Total records: {len(df):,}")

    st.dataframe(
        df,
        hide_index=True
    )

    st.caption(
        "Each row represents a product entry on an invoice. "
        "One order may contain multiple product entries."
    )
