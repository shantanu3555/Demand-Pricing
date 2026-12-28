"""Interactive dashboard. Run with:  streamlit run app.py"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from src import config, dashboard
from src.pricing import Rules

BLUE, INK, MUTED, GRID, SHADE = "#257de0", "#191919", "#666666", "#e7e7e7", "#efefef"

st.set_page_config(page_title="Retail Pricing Dashboard", page_icon=":material/sell:", layout="wide")


@st.cache_data
def load():
    reports = config.REPORTS / "real"
    holdout = json.loads((reports / "holdout_summary.json").read_text())
    backtest = pd.read_csv(reports / "pricing_backtest.csv").set_index("segment").loc["All"]
    return dashboard.load_products(), dashboard.load_forecasts(), holdout, backtest


def finish(chart, height: int):
    return (chart.properties(height=height)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=GRID, domain=False, ticks=False, labelColor=MUTED, titleColor=MUTED,
                            titleFontWeight="normal")
            .configure_legend(orient="top", title=None, labelColor=INK))


def profit_chart(product, curve: pd.DataFrame, rules: Rules, best: float, chosen: float):
    lo, hi = rules.bounds(product["base_price"])
    x = alt.X("price:Q", title="Regular price ($)", axis=alt.Axis(format="$.2f", grid=False),
              scale=alt.Scale(domain=[curve["price"].min(), curve["price"].max()], nice=False))
    y = alt.Y("profit:Q", title="Profit vs. today", axis=alt.Axis(format="+.0%"))
    edges = pd.DataFrame({"price": [curve["price"].min(), hi], "end": [lo, curve["price"].max()]})
    shade = alt.Chart(edges).mark_rect(color=SHADE).encode(x=x, x2="end:Q")
    band = alt.Chart(curve).mark_area(color=BLUE, opacity=0.15).encode(
        x=x, y=alt.Y("low:Q", title="Profit vs. today"), y2="high:Q")
    line = alt.Chart(curve).mark_line(color=BLUE, strokeWidth=2).encode(x=x, y=y)
    zero = alt.Chart(pd.DataFrame({"profit": [0]})).mark_rule(color="#c2c2c2").encode(y=y)

    # "Your price" is an open ring, so it stays readable on top of the other two markers.
    marks = pd.DataFrame({"price": [product["base_price"], best, chosen],
                          "marker": ["Today", "Best price", "Your price"]})
    marks["profit"] = dashboard.simulate(marks["price"], product["base_price"], product["beta"],
                                         rules.cost_ratio)["profit"]
    dots = alt.Chart(marks.iloc[:2]).mark_point(filled=True, size=80, opacity=1).encode(
        x=x, y=y, color=alt.Color("marker:N", scale=alt.Scale(domain=["Today", "Best price"], range=["#8a8a8a", INK])))
    ring = alt.Chart(marks.iloc[2:]).mark_point(filled=False, size=300, strokeWidth=2, color=INK, opacity=1
                                                ).encode(x=x, y=y)

    hover = alt.selection_point(nearest=True, on="pointerover", fields=["price"], empty=False)
    rule = alt.Chart(curve).mark_rule(color=MUTED).encode(
        x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("price:Q", title="Price", format="$.2f"),
                 alt.Tooltip("profit:Q", title="Profit", format="+.1%"),
                 alt.Tooltip("low:Q", title="Profit, low end", format="+.1%"),
                 alt.Tooltip("high:Q", title="Profit, high end", format="+.1%"),
                 alt.Tooltip("units:Q", title="Units", format="+.1%"),
                 alt.Tooltip("revenue:Q", title="Revenue", format="+.1%")]).add_params(hover)
    return finish(alt.layer(shade, zero, band, line, dots, ring, rule), 380)


def forecast_chart(f: pd.DataFrame):
    names = {"actual": "Actual sales", "forecast": "Model forecast"}
    long = f.rename(columns=names).melt("week", list(names.values()), "series", "index")
    line = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("week:T", title=None, axis=alt.Axis(format="%b %Y", grid=False, tickCount="month")),
        y=alt.Y("index:Q", title="Weekly sales (100 = average week)"),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(names.values()), range=[INK, BLUE])))
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["week"], empty=False)
    rule = alt.Chart(f).mark_rule(color=MUTED).encode(
        x="week:T", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("week:T", title="Week", format="%d %b %Y"),
                 alt.Tooltip("actual:Q", title="Actual", format=".0f"),
                 alt.Tooltip("forecast:Q", title="Forecast", format=".0f")]).add_params(hover)
    return finish(alt.layer(line, rule), 340)


products, forecasts, holdout, backtest = load()

st.title("Retail Demand & Pricing Dashboard")
st.markdown("Try a new price for a grocery product and see the projected effect on units, revenue and profit. "
            "Built on 156 weeks of sales from 77 stores (dunnhumby, 2009–2012).")

with st.sidebar:
    st.header("Product")
    category = st.selectbox("Category", sorted(products["category"].unique()))
    options = products[products["category"] == category].set_index("product_id")["name"]
    product_id = st.selectbox("Product", options.index, format_func=options.get)
    st.header("Assumptions")
    cost_pct = st.slider("Unit cost (% of today's price)", 50, 80, round(config.COST_RATIO * 100), 5, format="%d%%",
                         help="The dataset has no costs, so this is assumed. It strongly affects the best price.")
    cap_pct = st.slider("Largest price change allowed", 5, 20, round(config.MAX_PRICE_CHANGE * 100), 5, format="±%d%%")

rules = Rules(cost_ratio=cost_pct / 100, max_change=cap_pct / 100)
recs = dashboard.recommendations(products, rules)
product = recs.set_index("product_id", drop=False).loc[product_id]
base, best = float(product["base_price"]), round(float(product["new_price"]), 2)

tab_price, tab_all, tab_forecast, tab_about = st.tabs(
    ["Price simulator", "All recommendations", "Demand forecast", "How it works"])

with tab_price:
    st.subheader(product["name"])
    # The key includes the assumptions, so the slider returns to the best price when they change.
    chosen = st.slider("Your price", round(base * 0.7, 2), round(base * 1.3, 2), best, 0.01,
                       format="$%.2f", key=f"price-{product_id}-{cost_pct}-{cap_pct}")
    effect = dashboard.simulate(chosen, base, product["beta"], rules.cost_ratio)
    low, high = dashboard.simulate_range(chosen, product, rules.cost_ratio)
    cols = st.columns(4)
    cols[0].metric("Price change", f"{chosen / base - 1:+.1%}",
                   help=f"Today's price is \\${base:.2f}: the median regular price over the last 13 weeks of data")
    cols[1].metric("Units", f"{effect['units']:+.1%}")
    cols[2].metric("Revenue", f"{effect['revenue']:+.1%}")
    cols[3].metric("Profit", f"{effect['profit']:+.1%}",
                   help=f"95% range {low:+.1%} to {high:+.1%}, from the uncertainty in price sensitivity")
    lo, hi = rules.bounds(base)
    if not lo - 0.01 <= chosen <= hi + 0.01:
        st.warning(f"Outside the pricing rules (\\${lo:.2f} to \\${hi:.2f}). Projections are less reliable this far "
                   "from today's price.")
    st.markdown(f"**Best price: \\${best:.2f}** ({best / base - 1:+.1%}, {product['why']}). "
                f"Price sensitivity is {product['beta']:.2f}: a 1% price rise changes units by about "
                f"{product['beta']:.1f}%.")
    st.altair_chart(profit_chart(product, dashboard.profit_curve(product, rules.cost_ratio), rules, best, chosen),
                    width="stretch")
    st.caption("Open ring: your price. Shaded band: 95% range. Gray areas: outside the pricing rules. "
               "These are model projections, not observed results.")

with tab_all:
    st.subheader(f"Best price for all {len(recs)} products")
    show = recs[["category", "name", "base_price", "new_price", "change", "units", "revenue", "profit",
                 "profit_low", "profit_high", "beta", "why"]].copy()
    if not st.toggle("Show every category", value=True):
        show = show[show["category"] == category]
    percent = ["change", "units", "revenue", "profit", "profit_low", "profit_high"]
    show[percent] *= 100
    pct = st.column_config.NumberColumn
    st.dataframe(show, hide_index=True, width="stretch", height=560, column_config={
        "category": "Category", "name": "Product",
        "base_price": pct("Today", format="$%.2f"), "new_price": pct("Best price", format="$%.2f"),
        "change": pct("Price change", format="%+.1f%%"), "units": pct("Units", format="%+.1f%%"),
        "revenue": pct("Revenue", format="%+.1f%%"), "profit": pct("Profit", format="%+.1f%%"),
        "profit_low": pct("Profit, low", format="%+.1f%%"), "profit_high": pct("Profit, high", format="%+.1f%%"),
        "beta": pct("Price sensitivity", format="%.2f"), "why": "Why"})
    st.download_button("Download as CSV", show.round(2).to_csv(index=False), "price_recommendations.csv", "text/csv")

with tab_forecast:
    st.subheader(product["name"])
    f = forecasts[forecasts["product_id"] == product_id]
    model_error = dashboard.wmape(f["actual"], f["forecast"])
    naive_error = dashboard.wmape(f["actual"], f["last_week"])
    cols = st.columns(2)
    cols[0].metric("Forecast error, this product", f"{model_error:.1%}")
    cols[1].metric("Error if you just repeat last week", f"{naive_error:.1%}")
    st.altair_chart(forecast_chart(f), width="stretch")
    st.caption(f"One-week-ahead forecasts for the final {f['week'].nunique()} weeks, which the model did not train on, "
               "added up over stores. Totals are easier to predict than single stores: per store and week, across all "
               f"products, the error is {holdout['best_model_wmape']:.1%}, against "
               f"{holdout['best_baseline_wmape']:.1%} for repeating last week.")
    with st.expander("Show the numbers"):
        st.dataframe(f[["week", "actual", "forecast"]], hide_index=True, column_config={
            "week": st.column_config.DateColumn("Week"), "actual": "Actual (index)", "forecast": "Forecast (index)"})

with tab_about:
    st.markdown(f"""
#### Method
1. **Forecast:** LightGBM predicts weekly units per store and product from past sales, price, promotions and season.
2. **Price sensitivity:** a regression per product separates the effect of price from ads, displays and season.
3. **Best price:** the price with the highest projected profit, within a minimum margin and a maximum price change.

#### Main result
Prices set using only earlier data project **{backtest['profit_change']:+.1%} profit**
({backtest['profit_change_min']:+.1%} to {backtest['profit_change_max']:+.1%}) over the final 26 weeks, with {backtest['units_change']:+.1%} units.
This assumes unit cost is {config.COST_RATIO:.0%} of the regular price; the sliders do not change it.

#### Limits
- Profit gains are projections. A store-level A/B test would be needed to confirm them.
- Costs are assumed, because the dataset has none.
- Sensitivity comes mostly from temporary price cuts, and shoppers may react differently to a permanent change.
- Each product is treated separately, so shoppers switching between products is not modelled.
""")
