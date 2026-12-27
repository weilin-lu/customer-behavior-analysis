import pandas as pd


def load_and_clean_data(excel_path, file_modified_time):
    # 文件修改时间用于让 Streamlit 在 Excel 更新后重新读取数据。
    data = pd.read_excel(
        excel_path,
        dtype={"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"},
    )
    report = [{"Step": "Original records", "Records": len(data)}]

    # 统一文本、日期和数值格式
    for column in ["InvoiceNo", "StockCode", "CustomerID", "Description", "Country"]:
        data[column] = data[column].astype("string").str.strip().replace("", pd.NA)
    data["CustomerID"] = data["CustomerID"].str.replace(r"\.0$", "", regex=True)
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    for column in ["Quantity", "UnitPrice"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").replace(
            [float("inf"), float("-inf")], float("nan")
        )

    # 去掉关键字段缺失、完全重复、取消或无效的记录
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
