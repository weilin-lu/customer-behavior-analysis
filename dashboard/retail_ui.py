from pathlib import Path

import altair as alt
import streamlit as st

TEAL = "#187F72"
NAV = {
    "Overview": "home", "Customers": "group", "Products": "sell",
    "Monthly Sales": "bar_chart",
    "Segmentation": "layers", "Sales Forecasting": "trending_up",
    "Transactions": "receipt_long",
}


def navigate(page):
    st.session_state.page = page


def sidebar():
    st.html(Path(__file__).with_name("styles.css"))
    current = st.session_state.setdefault("page", "Overview")
    with st.sidebar:
        with st.container(key="brand"):
            st.markdown(":material/shopping_bag: **Retail Analytics**")
        for page, icon in NAV.items():
            st.button(page, icon=f":material/{icon}:", width="stretch",
                      type="primary" if current == page else "tertiary",
                      on_click=navigate, args=(page,))
        st.html('<div class="source"><b>UCI Online Retail</b><br>Historical dataset</div>')
    return current


def heading(title, subtitle):
    st.title(title, anchor=False)
    st.html(f'<div class="subtitle">{subtitle}</div>')


def chart(plot, height):
    styled = (plot.properties(height=height)
              .configure(background="transparent", font="sans-serif")
              .configure_view(stroke=None)
              .configure_axis(domain=False, ticks=False, labelPadding=9, titlePadding=12,
                              gridColor="#E4E9E7", labelColor="#53677A", titleColor="#53677A",
                              labelFontSize=12, titleFontSize=12))
    st.altair_chart(styled, theme=None, use_container_width=True)


def overview(df, report, monthly, popular):
    heading("Retail overview", "Explore historical sales and customer behavior across UCI Online Retail transactions.")
    values = [
        ("paid", "Purchase amount", f"£{df.TotalAmount.sum():,.2f}"),
        ("shopping_cart", "Orders", f"{df.InvoiceNo.nunique():,}"),
        ("person", "Customers", f"{df.CustomerID.nunique():,}"),
        ("inventory_2", "Product records", f"{len(df):,}"),
    ]
    with st.container(key="metrics"):
        for col, (icon, label, value) in zip(st.columns(4), values):
            with col.container(border=True):
                st.markdown(f":material/{icon}: **{label}**")
                st.html(f'<div class="amount">{value}</div>')

    left, right = st.columns([1.2, 1])
    with left.container(border=True):
        st.subheader("Monthly sales", anchor=False)
        plot = alt.Chart(monthly.reset_index()).mark_line(color=TEAL, strokeWidth=3).encode(
            x=alt.X("Month:T", title=None, axis=alt.Axis(format="%b %y", tickCount=5, grid=False)),
            y=alt.Y("PurchaseAmount:Q", title=None, axis=alt.Axis(labelExpr="'£' + format(datum.value, '~s')", tickCount=4)),
            tooltip=[alt.Tooltip("Month:T", format="%B %Y"),
                     alt.Tooltip("PurchaseAmount:Q", title="Sales (£)", format=",.2f")])
        chart(plot, 195)
        st.caption("December 2011 includes sales through 9 December only.")
    with right.container(border=True):
        st.subheader("Popular products", anchor=False)
        products = popular.head(5).copy()
        products["Name"] = products.Description.str.title()
        plot = alt.Chart(products).mark_bar(color=TEAL, cornerRadiusEnd=4, size=20).encode(
            y=alt.Y("Name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=145)),
            x=alt.X("QuantitySold:Q", title=None, axis=alt.Axis(format="~s", tickCount=4, grid=False)),
            tooltip=["StockCode", "Description", alt.Tooltip("QuantitySold:Q", title="Units", format=",")])
        chart(plot, 195)
        st.caption("Top five products by units sold.")
    with st.expander("**Data quality**　 · 　View cleaning summary", icon=":material/layers:"):
        st.dataframe(report, hide_index=True)
        st.caption("Missing customer IDs, cancellations, exact duplicates and non-positive quantities "
                   "or prices are excluded. Purchase amounts exclude return adjustments.")
