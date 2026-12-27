"""Financial Portfolio Intelligence & Decision Analytics Platform."""

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import analytics as an
import auth
import market_data as md
import storage

# --------------------------------------------------------------------------
# Config + styling
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Portfolio Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)
pio.templates.default = "plotly_white"

st.markdown(
    """
    <style>
      div[data-testid="stMetricValue"] { font-size: 1.3rem; }
      div[data-testid="stMetricLabel"] { font-size: 0.78rem; color: #555555; }
      h1 { font-size: 1.55rem; }
      h2 { font-size: 1.25rem; }
      h3 { font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Auth (must come before anything that uses `user`)
# --------------------------------------------------------------------------
user = auth.auth_gate()

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
DEFAULT_PORTFOLIO = [
    {"Ticker": "AAPL",  "Quantity": 10.0, "Purchase Price": 150.00},
    {"Ticker": "MSFT",  "Quantity": 5.0,  "Purchase Price": 280.00},
    {"Ticker": "GOOGL", "Quantity": 8.0,  "Purchase Price": 110.00},
]
PERIODS = {"1M": "1mo", "3M": "3mo", "6M": "6mo", "1Y": "1y", "2Y": "2y"}
BENCHMARKS = {"NIFTY 50": "^NSEI", "S&P 500": "^GSPC"}

# --------------------------------------------------------------------------
# Ensure portfolio names exist for this user (migrate legacy if present)
# --------------------------------------------------------------------------
if "portfolio_names" not in st.session_state:
    names = storage.list_portfolio_names(user)
    if not names:
        legacy = storage.load_portfolio(user)
        if legacy and legacy.get("holdings"):
            storage.save_named_portfolio(
                user, "Default", legacy["holdings"], legacy.get("settings", {})
            )
        else:
            storage.save_named_portfolio(
                user, "Default", [dict(r) for r in DEFAULT_PORTFOLIO],
                {"period": "1Y", "benchmark": "S&P 500", "risk_free": 0.06},
            )
        names = ["Default"]
    st.session_state["portfolio_names"] = names

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("Portfolio Intelligence")
    st.caption(f"Signed in as **{user}**")
    if st.button("Log out", use_container_width=True):
        for k in [
            "user", "portfolio_loaded", "portfolio", "period_key",
            "benchmark_key", "risk_free", "dirty", "portfolio_names",
            "portfolio_name", "loaded_portfolio_name", "last_upload_id",
            "_pending_portfolio",
        ]:
            st.session_state.pop(k, None)
        st.rerun()

    st.divider()
    page = st.radio(
        "Navigate",
        [
            "Portfolio Overview",
            "Performance Analytics",
            "Risk & Diversification",
            "Scenario Simulator",
            "Consulting Report",
        ],
    )

    st.divider()
    st.subheader("Portfolio")

    # Handle pending name switch BEFORE selectbox is instantiated
    if "_pending_portfolio" in st.session_state:
        st.session_state["portfolio_name"] = st.session_state.pop("_pending_portfolio")

    if (
        "portfolio_name" not in st.session_state
        or st.session_state["portfolio_name"] not in st.session_state["portfolio_names"]
    ):
        st.session_state["portfolio_name"] = st.session_state["portfolio_names"][0]

    portfolio_name = st.selectbox(
        "Active portfolio", st.session_state["portfolio_names"], key="portfolio_name"
    )

    with st.expander("New portfolio"):
        new_name = st.text_input("Name", key="new_portfolio_name")
        if st.button("Create", key="create_portfolio"):
            nm = new_name.strip()
            if not nm:
                st.warning("Enter a name.")
            elif nm in st.session_state["portfolio_names"]:
                st.warning("Name already exists.")
            else:
                # copy current holdings as starting point
                storage.save_named_portfolio(
                    user, nm,
                    [dict(r) for r in st.session_state.get("portfolio", DEFAULT_PORTFOLIO)],
                    {
                        "period": st.session_state.get("period_key", "1Y"),
                        "benchmark": st.session_state.get("benchmark_key", "S&P 500"),
                        "risk_free": st.session_state.get("risk_free", 0.06),
                    },
                )
                st.session_state["portfolio_names"].append(nm)
                st.session_state["_pending_portfolio"] = nm
                st.rerun()

    # Load selected portfolio into session state when it changes
    if st.session_state.get("loaded_portfolio_name") != portfolio_name:
        saved = storage.load_named_portfolio(user, portfolio_name)
        if saved:
            st.session_state["portfolio"] = saved.get("holdings") or [dict(r) for r in DEFAULT_PORTFOLIO]
            s = saved.get("settings", {})
            st.session_state["period_key"] = s.get("period", "1Y")
            st.session_state["benchmark_key"] = s.get("benchmark", "S&P 500")
            st.session_state["risk_free"] = float(s.get("risk_free", 0.06))
        else:
            st.session_state["portfolio"] = [dict(r) for r in DEFAULT_PORTFOLIO]
            st.session_state["period_key"] = "1Y"
            st.session_state["benchmark_key"] = "S&P 500"
            st.session_state["risk_free"] = 0.06
        st.session_state["loaded_portfolio_name"] = portfolio_name
        st.session_state["dirty"] = False

    # Add stock with live search
    with st.expander("Add stock", expanded=False):
        query = st.text_input("Search or enter ticker", key="search_query")
        symbol = None
        if query.strip():
            results = md.search_tickers(query)
            if results:
                labels = [f"{r['symbol']} — {r['name']}" for r in results]
                choice = st.selectbox("Matches", labels, key="search_choice")
                symbol = results[labels.index(choice)]["symbol"]
            else:
                symbol = query.upper().strip()
                st.caption(f"Using raw ticker: {symbol}")
            qty = st.number_input("Quantity", 0.0, value=1.0, step=1.0, key="new_qty")
            price = st.number_input("Purchase price", 0.0, value=0.0, step=0.01, key="new_price")
            if st.button("Add", disabled=not symbol):
                if symbol in {r["Ticker"] for r in st.session_state["portfolio"]}:
                    st.warning(f"{symbol} already in portfolio.")
                else:
                    st.session_state["portfolio"].append(
                        {"Ticker": symbol, "Quantity": qty, "Purchase Price": price}
                    )
                    st.session_state["dirty"] = True
                    st.rerun()

    # Holdings editor
    if not st.session_state.get("portfolio"):
        st.caption("No holdings yet.")

    for i, row in enumerate(st.session_state.get("portfolio", [])):
        t = row["Ticker"]
        c1, c2, c3, c4 = st.columns([2, 1.3, 1.5, 0.5])
        c1.markdown(f"**{t}**")
        new_qty = c2.number_input(
            "Q", value=float(row["Quantity"]), min_value=0.0, step=1.0,
            key=f"q_{t}", label_visibility="collapsed",
        )
        new_price = c3.number_input(
            "P", value=float(row["Purchase Price"]), min_value=0.0, step=0.01,
            key=f"p_{t}", label_visibility="collapsed",
        )
        if new_qty != row["Quantity"] or new_price != row["Purchase Price"]:
            row["Quantity"] = new_qty
            row["Purchase Price"] = new_price
            st.session_state["dirty"] = True
        if c4.button("✕", key=f"d_{t}"):
            st.session_state["portfolio"].pop(i)
            st.session_state["dirty"] = True
            for k in (f"q_{t}", f"p_{t}", f"d_{t}"):
                st.session_state.pop(k, None)
            st.rerun()

    st.divider()
    st.subheader("Settings")

    period_keys = list(PERIODS.keys())
    cur_period = st.session_state.get("period_key", "1Y")
    p_idx = period_keys.index(cur_period) if cur_period in period_keys else 3
    new_period = st.selectbox("Analysis period", period_keys, index=p_idx)
    if new_period != st.session_state.get("period_key"):
        st.session_state["period_key"] = new_period
        st.session_state["dirty"] = True

    cur_rf_pct = float(st.session_state.get("risk_free", 0.06)) * 100
    new_rf_pct = st.number_input(
        "Risk-free rate (%)", 0.0, 20.0, value=cur_rf_pct, step=0.5
    )
    if abs(new_rf_pct / 100.0 - float(st.session_state.get("risk_free", 0.06))) > 1e-9:
        st.session_state["risk_free"] = new_rf_pct / 100.0
        st.session_state["dirty"] = True

    bench_keys = list(BENCHMARKS.keys())
    cur_bench = st.session_state.get("benchmark_key", "S&P 500")
    b_idx = bench_keys.index(cur_bench) if cur_bench in bench_keys else 1
    new_bench = st.selectbox("Benchmark", bench_keys, index=b_idx)
    if new_bench != st.session_state.get("benchmark_key"):
        st.session_state["benchmark_key"] = new_bench
        st.session_state["dirty"] = True

    save_label = "💾 Save changes" if st.session_state.get("dirty") else "✓ Saved"
    if st.button(
        save_label, use_container_width=True,
        type="primary" if st.session_state.get("dirty") else "secondary",
    ):
        settings = {
            "period": st.session_state["period_key"],
            "benchmark": st.session_state["benchmark_key"],
            "risk_free": st.session_state["risk_free"],
        }
        ok, msg = storage.save_named_portfolio(
            user, portfolio_name, st.session_state["portfolio"], settings
        )
        if ok:
            st.session_state["dirty"] = False
            st.success(msg)
        else:
            st.error(msg)

    # Import / Export
    with st.expander("Import / Export"):
        current_df = pd.DataFrame(
            st.session_state.get("portfolio", []),
            columns=["Ticker", "Quantity", "Purchase Price"],
        )
        st.download_button(
            "⬇ Export holdings CSV",
            current_df.to_csv(index=False),
            file_name="holdings.csv",
            mime="text/csv",
            use_container_width=True,
        )

        uploaded = st.file_uploader("⬆ Import CSV", type="csv", key="upload_csv")
        if uploaded is not None:
            uid = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("last_upload_id") != uid:
                st.session_state["last_upload_id"] = uid
                imp = pd.read_csv(uploaded)
                cols = ["Ticker", "Quantity", "Purchase Price"]
                if not set(cols).issubset(imp.columns):
                    st.error("CSV must contain columns: Ticker, Quantity, Purchase Price")
                else:
                    st.session_state["portfolio"] = imp[cols].to_dict("records")
                    st.session_state["dirty"] = True
                    st.success(f"Loaded {len(imp)} holdings. Click Save changes.")
                    st.rerun()

# --------------------------------------------------------------------------
# Clean portfolio
# --------------------------------------------------------------------------
portfolio = pd.DataFrame(st.session_state.get("portfolio", []))
if not portfolio.empty and {"Ticker", "Quantity", "Purchase Price"}.issubset(portfolio.columns):
    portfolio["Ticker"] = portfolio["Ticker"].astype(str).str.strip().str.upper()
    portfolio["Quantity"] = pd.to_numeric(portfolio["Quantity"], errors="coerce")
    portfolio["Purchase Price"] = pd.to_numeric(portfolio["Purchase Price"], errors="coerce")
    portfolio = portfolio[portfolio["Ticker"] != ""]
    portfolio = portfolio.dropna(subset=["Quantity", "Purchase Price"])
    portfolio = portfolio[(portfolio["Quantity"] > 0) & (portfolio["Purchase Price"] > 0)]
    portfolio = portfolio.drop_duplicates(subset="Ticker", keep="first")

if portfolio.empty:
    st.info("Add at least one holding in the sidebar to see analytics.")
    st.stop()

tickers = tuple(portfolio["Ticker"].tolist())
shares = pd.Series(portfolio["Quantity"].to_numpy(float), index=portfolio["Ticker"].to_numpy())
buy_prices = pd.Series(
    portfolio["Purchase Price"].to_numpy(float), index=portfolio["Ticker"].to_numpy()
)

period = PERIODS[st.session_state["period_key"]]
bench_label = st.session_state["benchmark_key"]
bench_ticker = BENCHMARKS[bench_label]
risk_free = st.session_state["risk_free"]

# --------------------------------------------------------------------------
# Fetch market data
# --------------------------------------------------------------------------
with st.spinner("Fetching market data..."):
    prices = md.fetch_close(tickers, period)
    bench_prices = md.fetch_close((bench_ticker,), period)

if prices.empty:
    st.error("Could not fetch market data. Check your connection or ticker symbols.")
    st.stop()

missing = [t for t in tickers if t not in prices.columns]
if missing:
    st.warning(f"No data for: {', '.join(missing)}. Excluded.")
    keep = [t for t in tickers if t in prices.columns]
    if not keep:
        st.error("None of the entered tickers returned data.")
        st.stop()
    shares = shares.loc[keep]
    buy_prices = buy_prices.loc[keep]

clean_prices = an.prepare_prices(prices)
if clean_prices.empty or len(clean_prices) < 2:
    st.error("Not enough overlapping price history. Try a longer period.")
    st.stop()

# --------------------------------------------------------------------------
# Shared analytics
# --------------------------------------------------------------------------
values = an.portfolio_value_series(clean_prices, shares)
port_returns = an.daily_returns(values)
invested = an.total_invested(shares, buy_prices)
current = float(values.iloc[-1])
pnl = current - invested
ret_pct = pnl / invested if invested > 0 else float("nan")

ann_return = an.annualized_return(port_returns)
ann_vol = an.annualized_volatility(port_returns)
sharpe = an.sharpe_ratio(port_returns, risk_free)
sortino = an.sortino_ratio(port_returns, risk_free)
mdd = an.max_drawdown(values)
var_95 = an.historical_var(port_returns, 0.95)
cvar_95 = an.historical_cvar(port_returns, 0.95)

alloc = an.allocation(clean_prices, shares)
conc = an.concentration_metrics(alloc)
contrib = an.contribution_table(clean_prices, shares, buy_prices)
corr = an.correlation_matrix(clean_prices)
risk_contrib = an.risk_contribution(clean_prices, shares)

sector_map = md.fetch_sectors(tuple(alloc.index))
sector_alloc = alloc.rename(index=sector_map).groupby(level=0).sum()
sector_w = sector_alloc / sector_alloc.sum() if not sector_alloc.empty else pd.Series(dtype=float)

combined = pd.DataFrame()
port_cum = bench_cum = excess = beta_val = alpha_val = float("nan")
bench_ret = pd.Series(dtype=float)
if bench_prices is not None and not bench_prices.empty:
    bench_ret = an.daily_returns(bench_prices.iloc[:, 0])
    beta_val = an.beta(port_returns, bench_ret)
    alpha_val = an.alpha(port_returns, bench_ret, risk_free)
    combined = an.benchmark_comparison(port_returns, bench_prices)
    if not combined.empty and len(combined) >= 2:
        port_cum = float((1.0 + combined["Portfolio"]).prod() - 1.0)
        bench_cum = float((1.0 + combined["Benchmark"]).prod() - 1.0)
        excess = port_cum - bench_cum

risk_label = an.risk_profile(ann_vol, beta_val)


def _fmt(x: float, pct: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "N/A"
    return f"{x * 100:,.2f}%" if pct else f"{x:,.2f}"


ctx = {
    "values": values, "port_returns": port_returns, "invested": invested,
    "current": current, "pnl": pnl, "ret_pct": ret_pct,
    "ann_return": ann_return, "ann_vol": ann_vol, "sharpe": sharpe,
    "sortino": sortino, "mdd": mdd, "var_95": var_95, "cvar_95": cvar_95,
    "alloc": alloc, "conc": conc, "contrib": contrib, "corr": corr,
    "risk_contrib": risk_contrib, "combined": combined, "port_cum": port_cum,
    "bench_cum": bench_cum, "excess": excess, "beta_val": beta_val,
    "alpha_val": alpha_val, "bench_label": bench_label, "bench_prices": bench_prices,
    "bench_ret": bench_ret, "risk_free": risk_free, "risk_label": risk_label,
    "clean_prices": clean_prices, "shares": shares, "buy_prices": buy_prices,
    "period_label": st.session_state["period_key"],
    "sector_map": sector_map, "sector_w": sector_w,
}


# --------------------------------------------------------------------------
# PAGE 1 — Portfolio Overview
# --------------------------------------------------------------------------
def page_overview(c):
    st.title("Portfolio Overview")
    st.caption(
        f"Data as of **{c['clean_prices'].index.max().date()}** · "
        f"Refreshed **{datetime.now():%Y-%m-%d %H:%M}** · Adjusted close prices via Yahoo Finance."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Portfolio Value", _fmt(c["current"]))
    m2.metric("Invested Capital", _fmt(c["invested"]))
    m3.metric(
        "Profit / Loss", _fmt(c["pnl"]),
        delta=_fmt(c["ret_pct"], pct=True) if np.isfinite(c["ret_pct"]) else None,
    )
    m4.metric("Return", _fmt(c["ret_pct"], pct=True))
    m5.metric("Sharpe Ratio", _fmt(c["sharpe"]))

    st.divider()

    st.subheader("Portfolio Performance")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=c["values"].index, y=c["values"].values, mode="lines",
        name="Portfolio Value", line=dict(color="#1f77b4", width=2),
    ))
    fig.update_layout(
        height=340, margin=dict(l=0, r=0, t=10, b=0),
        yaxis_title="Portfolio Value", showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns([1, 1])

    with c1:
        st.subheader("Asset Allocation")
        if not c["alloc"].empty:
            fig2 = go.Figure(data=[go.Pie(
                labels=c["alloc"].index, values=c["alloc"].values,
                hole=0.55, textinfo="label+percent", sort=False,
            )])
            fig2.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

    with c2:
        st.subheader("Contribution to P/L")
        if not c["contrib"].empty:
            ct = c["contrib"].sort_values("P/L")
            colors = ["#d62728" if v < 0 else "#2ca02c" for v in ct["P/L"]]
            fig3 = go.Figure(go.Bar(
                x=ct["P/L"].values, y=ct.index, orientation="h",
                marker_color=colors,
                text=[f"{v:+,.0f}" for v in ct["P/L"].values],
                textposition="outside",
            ))
            fig3.update_layout(
                height=340, margin=dict(l=0, r=0, t=10, b=0),
                xaxis_title="P/L", showlegend=False,
            )
            st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Individual Stock Performance (Start = 100)")
    norm = an.normalized_performance(c["clean_prices"])
    fig4 = go.Figure()
    for col in norm.columns:
        fig4.add_trace(go.Scatter(x=norm.index, y=norm[col], mode="lines", name=col))
    fig4.update_layout(
        height=340, margin=dict(l=0, r=0, t=10, b=0),
        yaxis_title="Indexed Value",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.divider()
    st.subheader("🎯 Rebalancing — Target Allocation")
    st.caption("Set target weights (must sum to 100%). Illustrative only — excludes costs, taxes, brokerage.")

    current_w = (c["alloc"] / c["alloc"].sum()) * 100
    rebal_df = pd.DataFrame({
        "Ticker": current_w.index,
        "Current %": current_w.round(1).values,
        "Target %": round(100.0 / len(current_w), 1),
    })
    edited = st.data_editor(
        rebal_df, use_container_width=True, hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn(disabled=True),
            "Current %": st.column_config.NumberColumn(disabled=True, format="%.1f%%"),
            "Target %": st.column_config.NumberColumn(
                min_value=0.0, max_value=100.0, step=1.0, format="%.1f%%"
            ),
        },
        key=f"rebal_{'_'.join(current_w.index)}",
    )
    total_target = float(edited["Target %"].sum())
    if abs(total_target - 100.0) > 0.5:
        st.warning(f"Targets sum to {total_target:.1f}%. Must equal 100%.")
    else:
        edited["Deviation %"] = edited["Target %"] - edited["Current %"]
        edited["Target Value"] = c["current"] * edited["Target %"] / 100
        edited["Buy / Sell"] = c["current"] * edited["Deviation %"] / 100
        st.dataframe(
            edited.style.format({
                "Current %": "{:.1f}%",
                "Target %": "{:.1f}%",
                "Deviation %": "{:+.1f}%",
                "Target Value": "{:,.2f}",
                "Buy / Sell": "{:+,.2f}",
            }),
            use_container_width=True, hide_index=True,
        )


# --------------------------------------------------------------------------
# PAGE 2 — Performance Analytics
# --------------------------------------------------------------------------
def page_performance(c):
    st.title("Performance Analytics")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Return", _fmt(c["ret_pct"], pct=True))
    m2.metric("Annualized Return", _fmt(c["ann_return"], pct=True))
    m3.metric("Annualized Volatility", _fmt(c["ann_vol"], pct=True))
    m4.metric("Max Drawdown", _fmt(c["mdd"], pct=True))

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Sharpe Ratio", _fmt(c["sharpe"]))
    m6.metric("Sortino Ratio", _fmt(c["sortino"]))
    m7.metric("Beta", _fmt(c["beta_val"]))
    m8.metric("Alpha", _fmt(c["alpha_val"], pct=True))

    st.divider()

    if not c["combined"].empty:
        st.subheader(f"Cumulative Return — Portfolio vs {c['bench_label']}")
        cum = an.cumulative_returns(c["combined"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=cum.index, y=cum["Portfolio"] * 100, mode="lines",
            name="Portfolio", line=dict(color="#1f77b4", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=cum.index, y=cum["Benchmark"] * 100, mode="lines",
            name=c["bench_label"], line=dict(color="#7f7f7f", width=2, dash="dash"),
        ))
        fig.update_layout(
            height=340, margin=dict(l=0, r=0, t=10, b=0),
            yaxis_title="Cumulative Return (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Daily Return Distribution")
    if len(c["port_returns"]) > 5:
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=c["port_returns"] * 100, nbinsx=40, name="Daily Return",
            marker_color="#1f77b4",
        ))
        if np.isfinite(c["var_95"]):
            fig2.add_vline(
                x=-c["var_95"] * 100, line_dash="dash", line_color="#d62728",
                annotation_text=f"VaR 95%: -{c['var_95']*100:.2f}%",
                annotation_position="top left",
            )
        fig2.update_layout(
            height=340, margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title="Daily Return (%)", yaxis_title="Frequency",
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)

        v1, v2 = st.columns(2)
        v1.metric("Historical VaR (95%)", _fmt(c["var_95"], pct=True),
                  help="Worst daily loss threshold exceeded 5% of the time.")
        v2.metric("Historical CVaR (95%)", _fmt(c["cvar_95"], pct=True),
                  help="Average of losses beyond the VaR threshold.")

    if not c["combined"].empty:
        st.subheader(f"Scorecard — Portfolio vs {c['bench_label']}")
        score = pd.DataFrame([
            {"Metric": "Cumulative return",
             "Portfolio": f"{c['port_cum']:.1%}",
             c["bench_label"]: f"{c['bench_cum']:.1%}"},
            {"Metric": "Annualized return",
             "Portfolio": f"{an.annualized_return(c['combined']['Portfolio']):.1%}",
             c["bench_label"]: f"{an.annualized_return(c['combined']['Benchmark']):.1%}"},
            {"Metric": "Annualized volatility",
             "Portfolio": f"{an.annualized_volatility(c['combined']['Portfolio']):.1%}",
             c["bench_label"]: f"{an.annualized_volatility(c['combined']['Benchmark']):.1%}"},
            {"Metric": "Sharpe ratio",
             "Portfolio": f"{an.sharpe_ratio(c['combined']['Portfolio'], c['risk_free']):.2f}",
             c["bench_label"]: f"{an.sharpe_ratio(c['combined']['Benchmark'], c['risk_free']):.2f}"},
            {"Metric": "Max drawdown",
             "Portfolio": f"{an.max_drawdown((1 + c['combined']['Portfolio']).cumprod()):.1%}",
             c["bench_label"]: f"{an.max_drawdown((1 + c['combined']['Benchmark']).cumprod()):.1%}"},
        ])
        st.dataframe(score, use_container_width=True, hide_index=True)
        st.caption(
            "Aligned on dates where both portfolio and benchmark have data (inner join). "
            "Different trading calendars exclude some dates. No FX adjustment."
        )

    st.subheader("Monthly Returns Heatmap")
    if len(c["port_returns"]) >= 20:
        try:
            monthly = (1 + c["port_returns"]).resample("ME").prod() - 1
        except ValueError:
            monthly = (1 + c["port_returns"]).resample("M").prod() - 1
        heat = pd.DataFrame({
            "Year": monthly.index.year,
            "Month": monthly.index.strftime("%b"),
            "Return": monthly.values * 100,
        }).pivot(index="Year", columns="Month", values="Return")
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        heat = heat.reindex(columns=[mo for mo in month_order if mo in heat.columns])
        fig = px.imshow(
    heat, text_auto=".1f", aspect="auto",
    color_continuous_scale="RdYlGn",
    color_continuous_midpoint=0,
)
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Rolling 60-Day Metrics")
    if len(c["port_returns"]) >= 60:
        roll_vol = c["port_returns"].rolling(60).std() * np.sqrt(252) * 100
        roll_ret = c["port_returns"].rolling(60).mean() * 252
        roll_sharpe = (roll_ret - c["risk_free"]) / (roll_vol / 100).replace(0, np.nan)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=roll_vol.index, y=roll_vol, mode="lines",
            name="Rolling Volatility (%)", line=dict(color="#1f77b4"),
        ))
        fig.add_trace(go.Scatter(
            x=roll_sharpe.index, y=roll_sharpe, mode="lines",
            name="Rolling Sharpe", yaxis="y2", line=dict(color="#d62728"),
        ))
        fig.update_layout(
            height=340, margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(title="Volatility (%)"),
            yaxis2=dict(title="Sharpe", overlaying="y", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------
# PAGE 3 — Risk & Diversification
# --------------------------------------------------------------------------
def page_risk(c):
    st.title("Risk & Diversification")

    st.subheader("Risk Metrics")
    rm = pd.DataFrame([
        {"Metric": "Annualized volatility", "Value": f"{c['ann_vol']:.1%}"},
        {"Metric": "Sharpe ratio", "Value": f"{c['sharpe']:.2f}"},
        {"Metric": "Sortino ratio", "Value": f"{c['sortino']:.2f}"},
        {"Metric": "Max drawdown", "Value": f"{c['mdd']:.1%}"},
        {"Metric": "Beta vs benchmark", "Value": f"{c['beta_val']:.2f}"},
        {"Metric": "Historical VaR 95%", "Value": f"{c['var_95']:.2%}"},
        {"Metric": "Historical CVaR 95%", "Value": f"{c['cvar_95']:.2%}"},
        {"Metric": "Risk profile (vol-based)", "Value": c["risk_label"]},
    ])
    st.dataframe(rm, use_container_width=True, hide_index=True)

    st.subheader("Concentration")
    if c["conc"]:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Top Holding", f"{c['conc']['top1']:.1%}")
        k2.metric("Top-3 Holdings", f"{c['conc']['top3']:.1%}")
        k3.metric("Effective N", f"{c['conc']['effective_n']:.1f}")
        k4.metric("HHI", f"{c['conc']['hhi']:.2f}",
                  help="<0.15 diversified · >0.25 concentrated")

    st.divider()

    st.subheader("Sector Exposure")
    sector_w = c["sector_w"]
    if sector_w.empty:
        st.info("Sector data unavailable.")
    else:
        fig = go.Figure(go.Bar(
            x=sector_w.values * 100, y=sector_w.index, orientation="h",
            text=[f"{v*100:.1f}%" for v in sector_w.values],
            textposition="outside", marker_color="#1f77b4",
        ))
        fig.update_layout(
            height=300, margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title="Weight (%)", showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
        if sector_w.max() > 0.50:
            st.warning(
                f"**{sector_w.idxmax()}** is {sector_w.max():.0%} of the portfolio — "
                "sector concentration is high."
            )

    st.subheader("Correlation Matrix")
    if c["corr"].empty:
        st.info("Need at least two holdings with overlapping price history.")
    else:
        fig = px.imshow(
            c["corr"], text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        )
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

        high_pairs = []
        corr = c["corr"]
        cols = list(corr.columns)
        for i, t1 in enumerate(cols):
            for t2 in cols[i + 1:]:
                v = corr.loc[t1, t2]
                if v > 0.75:
                    high_pairs.append((t1, t2, v))
        if high_pairs:
            st.warning(
                "Highly correlated pairs (>0.75): "
                + ", ".join(f"**{a}/{b}** ({v:.2f})" for a, b, v in high_pairs)
                + " — these move together and provide limited diversification."
            )

    st.subheader("Risk Contribution")
    if c["risk_contrib"].empty:
        st.info("Cannot compute risk contribution (need >1 ticker with returns).")
    else:
        rc = c["risk_contrib"]
        fig2 = go.Figure(go.Bar(
            x=rc["Risk Contribution"] * 100, y=rc.index, orientation="h",
            text=[f"{v*100:.1f}%" for v in rc["Risk Contribution"]],
            textposition="outside", marker_color="#1f77b4",
        ))
        fig2.update_layout(
            height=340, margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title="% of Portfolio Variance", showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(
            "Contribution to total portfolio variance = weight × marginal volatility. "
            "Compare with the weight to see which positions dominate risk."
        )

    st.subheader("Efficient Frontier (Random-Weight Simulation)")
    ef = an.efficient_frontier(c["clean_prices"], risk_free_rate=c["risk_free"])
    if ef.empty:
        st.info("Need at least two holdings with 20+ overlapping observations.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ef["Volatility"] * 100, y=ef["Return"] * 100,
            mode="markers",
            marker=dict(color=ef["Sharpe"], colorscale="Viridis", size=6, opacity=0.6),
            name="Random portfolios",
            hovertemplate="Vol %{x:.1f}%<br>Return %{y:.1f}%<extra></extra>",
        ))
        if np.isfinite(c["ann_vol"]) and np.isfinite(c["ann_return"]):
            fig.add_trace(go.Scatter(
                x=[c["ann_vol"] * 100], y=[c["ann_return"] * 100],
                mode="markers+text", name="Your Portfolio",
                text=["You"], textposition="top center",
                marker=dict(color="#d62728", size=14, symbol="star"),
            ))
        mv = ef.loc[ef["Volatility"].idxmin()]
        fig.add_trace(go.Scatter(
            x=[mv["Volatility"] * 100], y=[mv["Return"] * 100],
            mode="markers+text", name="Min-Variance",
            text=["Min-Vol"], textposition="bottom center",
            marker=dict(color="#2ca02c", size=12, symbol="diamond"),
        ))
        fig.update_layout(
            height=420, margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title="Annualized Volatility (%)",
            yaxis_title="Annualized Return (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Each dot is a random long-only weight vector. No shorting, no transaction costs. "
            "Colour = Sharpe ratio. Shows the risk-return trade-off space your holdings span."
        )


# --------------------------------------------------------------------------
# PAGE 4 — Scenario Simulator
# --------------------------------------------------------------------------
def page_scenario(c):
    st.title("Scenario Simulator")
    st.caption("Deterministic what-if analysis. **Not a forecast** — for exploratory purposes only.")

    st.subheader("1. Market-level shock")
    market_shock_pct = st.select_slider(
        "Benchmark move",
        options=[-20, -15, -10, -5, 0, 5, 10, 15, 20],
        value=0,
        format_func=lambda x: f"{x:+d}%",
    )
    market_shock = market_shock_pct / 100.0
    market_effect = (
        c["current"] * market_shock * c["beta_val"]
        if np.isfinite(c["beta_val"]) else float("nan")
    )
    if np.isfinite(market_effect):
        st.metric(
            "Implied portfolio change", _fmt(market_effect),
            delta=_fmt(market_shock * c["beta_val"], pct=True),
            help=f"Beta {c['beta_val']:.2f} × benchmark shock {market_shock_pct:+d}%",
        )
    else:
        st.info("Beta unavailable — market-level shock cannot be applied.")

    st.divider()
    st.subheader("2. Per-stock shocks")
    shock_df = pd.DataFrame({
        "Ticker": c["alloc"].index,
        "Shock %": [0.0] * len(c["alloc"]),
    })
    edited = st.data_editor(
        shock_df, use_container_width=True, hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn(disabled=True),
            "Shock %": st.column_config.NumberColumn(
                min_value=-90.0, max_value=200.0, step=1.0, format="%+.1f%%"
            ),
        },
        key=f"shocks_{'_'.join(c['alloc'].index)}",
    )
    shocks = dict(zip(edited["Ticker"], edited["Shock %"] / 100.0))
    result = an.scenario_per_stock(c["current"], c["alloc"], shocks)

    if not result.empty:
        stock_effect = float(result["Delta"].sum())
        st.markdown(f"**Per-stock shock total change:** {_fmt(stock_effect)}")

        if np.isfinite(market_effect):
            combined_total = market_effect + stock_effect
            simulated_value = c["current"] + combined_total
            pct_change = combined_total / c["current"] if c["current"] > 0 else float("nan")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Current Value", _fmt(c["current"]))
            c2.metric("Simulated Value", _fmt(simulated_value))
            c3.metric("Absolute Change", _fmt(combined_total))
            c4.metric("Percentage Change", _fmt(pct_change, pct=True))

        st.subheader("Per-stock breakdown")
        st.dataframe(
            result.style.format({
                "Weight %": "{:.1f}%",
                "Shock %": "{:+.1f}%",
                "Current": "{:,.2f}",
                "Simulated": "{:,.2f}",
                "Delta": "{:+,.2f}",
            }),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "Combined scenario = market effect (via portfolio beta) + sum of per-stock shocks "
            "applied to current values. Linear approximation — ignores non-linearity, "
            "correlation breakdown, and idiosyncratic risk."
        )

    st.divider()
    st.subheader("3. Monte Carlo Projection (1-Year, Bootstrap)")
    if len(c["port_returns"]) >= 20:
        paths = an.monte_carlo_projection(c["port_returns"], c["current"])
        if not paths.empty:
            p5 = paths.quantile(0.05, axis=1)
            p50 = paths.quantile(0.50, axis=1)
            p95 = paths.quantile(0.95, axis=1)
            x = np.arange(len(paths))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=p95, mode="lines", name="95th pct",
                                     line=dict(color="#2ca02c")))
            fig.add_trace(go.Scatter(x=x, y=p50, mode="lines", name="Median",
                                     line=dict(color="#1f77b4", width=2)))
            fig.add_trace(go.Scatter(x=x, y=p5, mode="lines", name="5th pct",
                                     line=dict(color="#d62728")))
            fig.update_layout(
                height=340, margin=dict(l=0, r=0, t=10, b=0),
                xaxis_title="Trading days ahead", yaxis_title="Portfolio value",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                f"Bootstrap of {len(c['port_returns'])} historical daily returns, "
                f"500 paths × 252 days. Illustrative only — past return distribution "
                "is not a forecast."
            )

    st.divider()
    st.subheader("4. Sector-level shock")
    sector_w = c["sector_w"]
    sector_map = c["sector_map"]
    if sector_w.empty:
        st.info("Sector data unavailable.")
    else:
        sector_choice = st.selectbox("Sector to shock", list(sector_w.index), key="sec_shock")
        sector_shock_pct = st.slider("Shock %", -50, 50, -10, step=5, key="sec_shock_pct")
        if st.button("Apply sector shock", key="apply_sec"):
            shocked_tickers = [t for t, s in sector_map.items() if s == sector_choice]
            shocks_dict = {t: sector_shock_pct / 100.0 for t in shocked_tickers}
            res = an.scenario_per_stock(c["current"], c["alloc"], shocks_dict)
            if res.empty:
                st.info("No holdings mapped to that sector.")
            else:
                impact = float(res["Delta"].sum())
                pct_imp = impact / c["current"] if c["current"] > 0 else float("nan")
                st.metric(
                    f"Impact of {sector_shock_pct:+d}% on {sector_choice}",
                    _fmt(impact), delta=_fmt(pct_imp, pct=True),
                )
                st.dataframe(
                    res.style.format({
                        "Weight %": "{:.1f}%", "Shock %": "{:+.1f}%",
                        "Current": "{:,.2f}", "Simulated": "{:,.2f}",
                        "Delta": "{:+,.2f}",
                    }),
                    use_container_width=True, hide_index=True,
                )


# --------------------------------------------------------------------------
# PAGE 5 — Consulting Report
# --------------------------------------------------------------------------
def page_report(c):
    st.title("Consulting Diagnostic Report")
    st.caption(
        f"Generated {datetime.now():%Y-%m-%d %H:%M} · Period: {c['period_label']} · "
        f"Benchmark: {c['bench_label']}"
    )

    st.header("A. Executive Summary")
    bullets = []
    if np.isfinite(c["port_cum"]):
        bullets.append(
            f"Portfolio returned **{c['port_cum']:.1%}** vs **{c['bench_cum']:.1%}** "
            f"for {c['bench_label']} (excess **{c['excess']:+.1%}**)."
        )
    if np.isfinite(c["ret_pct"]):
        bullets.append(
            f"Total P/L on invested capital: **{c['pnl']:+,.2f}** (**{c['ret_pct']:+.1%}**)."
        )
    if np.isfinite(c["sharpe"]):
        bullets.append(
            f"Risk-adjusted: Sharpe **{c['sharpe']:.2f}**, Sortino **{c['sortino']:.2f}**, "
            f"annualized volatility **{c['ann_vol']:.1%}**."
        )
    if np.isfinite(c["mdd"]):
        bullets.append(f"Maximum drawdown: **{c['mdd']:.1%}**.")
    if c["conc"]:
        bullets.append(
            f"Concentration: top-1 **{c['conc']['top1']:.0%}**, effective N "
            f"**{c['conc']['effective_n']:.1f}**, HHI **{c['conc']['hhi']:.2f}**."
        )
    for b in bullets:
        st.markdown(f"- {b}")

    st.header("B. Performance Diagnosis")
    if not c["contrib"].empty and abs(c["contrib"]["P/L"].sum()) > 1e-6:
        best = c["contrib"]["P/L"].idxmax()
        worst = c["contrib"]["P/L"].idxmin()
        st.markdown(
            f"- **Best-performing holding:** {best} "
            f"({c['contrib'].loc[best, 'P/L']:+,.2f}, "
            f"{c['contrib'].loc[best, 'Share of P/L']:.0%} of P/L)"
        )
        st.markdown(
            f"- **Worst-performing holding:** {worst} "
            f"({c['contrib'].loc[worst, 'P/L']:+,.2f}, "
            f"{c['contrib'].loc[worst, 'Share of P/L']:.0%} of P/L)"
        )
        top2 = c["contrib"]["P/L"].nlargest(2).sum()
        total_pnl = float(c["contrib"]["P/L"].sum())
        if abs(total_pnl) > 1e-6 and abs(top2 / total_pnl) > 0.7:
            st.markdown(
                f"- **Gains concentrated:** top-2 holdings account for "
                f"**{abs(top2/total_pnl):.0%}** of total P/L."
            )

    if np.isfinite(c["excess"]):
        if c["excess"] > 0.02:
            st.markdown(f"- **Beat benchmark** by **{c['excess']:+.1%}** over the period.")
        elif c["excess"] < -0.02:
            st.markdown(f"- **Lagged benchmark** by **{c['excess']:+.1%}** over the period.")
        else:
            st.markdown("- **Roughly in line** with benchmark over the period.")

    st.header("C. Risk Assessment")
    if c["conc"]:
        if c["conc"]["top1"] > 0.40:
            st.markdown(
                f"- **Asset concentration:** largest position is "
                f"**{c['conc']['top1']:.0%}** of portfolio value."
            )
        if c["conc"]["effective_n"] < 3:
            st.markdown(
                f"- **Diversification:** effective N is "
                f"**{c['conc']['effective_n']:.1f}** — fewer independent "
                f"positions than the ticker count suggests."
            )

    if c["corr"] is not None and not c["corr"].empty:
        high_pairs = []
        cols = list(c["corr"].columns)
        for i, t1 in enumerate(cols):
            for t2 in cols[i + 1:]:
                v = c["corr"].loc[t1, t2]
                if v > 0.75:
                    high_pairs.append((t1, t2, v))
        if high_pairs:
            pairs_str = ", ".join(f"{a}/{b} ({v:.2f})" for a, b, v in high_pairs[:3])
            st.markdown(f"- **Correlation:** high correlation between {pairs_str}.")
        else:
            st.markdown("- **Correlation:** no pairs above 0.75 in this period.")

    if np.isfinite(c["ann_vol"]):
        st.markdown(
            f"- **Volatility:** annualized volatility **{c['ann_vol']:.1%}** "
            f"(risk profile: {c['risk_label']})."
        )
    if np.isfinite(c["mdd"]) and c["mdd"] < -0.15:
        st.markdown(
            f"- **Drawdown:** historical max drawdown **{c['mdd']:.1%}** — "
            f"meaningful downside exposure observed."
        )

    st.header("D. Actionable Insights")
    insights = []
    if c["conc"] and c["conc"]["top1"] > 0.40:
        top = c["alloc"].idxmax()
        insights.append(
            f"**{top}** represents {c['conc']['top1']:.0%} of portfolio value — "
            f"single-name risk warrants review."
        )
    if c["conc"] and c["conc"]["effective_n"] < 3:
        insights.append(
            f"Portfolio effective N is {c['conc']['effective_n']:.1f} — "
            f"adding low-correlation holdings could reduce idiosyncratic risk."
        )
    if c["corr"] is not None and not c["corr"].empty:
        cols = list(c["corr"].columns)
        high = [
            v for i, t1 in enumerate(cols)
            for t2 in cols[i + 1:] if (v := c["corr"].loc[t1, t2]) > 0.75
        ]
        if high:
            insights.append(
                f"{len(high)} pair(s) of holdings show correlation >0.75 — "
                f"diversification benefit may be limited."
            )
    if np.isfinite(c["mdd"]) and c["mdd"] < -0.15:
        insights.append(
            f"Historical drawdown of {c['mdd']:.1%} suggests downside exposure worth "
            f"stress-testing against the investor's tolerance."
        )
    if np.isfinite(c["excess"]):
        if c["excess"] < -0.02:
            insights.append(
                f"Portfolio underperformed {c['bench_label']} by {c['excess']:.1%} — "
                f"review weakest contributors against the selection thesis."
            )
        elif c["excess"] > 0.02:
            insights.append(
                f"Portfolio outperformed {c['bench_label']} by {c['excess']:.1%} — "
                f"document repeatable drivers of excess return."
            )
    if np.isfinite(c["sharpe"]) and c["sharpe"] < 0.5:
        insights.append(
            f"Sharpe ratio {c['sharpe']:.2f} — return per unit of risk is modest; "
            f"risk-adjusted efficiency may be an area to investigate."
        )
    if not insights:
        insights.append("No notable findings for the current portfolio configuration.")

    for i, ins in enumerate(insights[:5], 1):
        st.markdown(f"{i}. {ins}")

    st.caption(
        "This report is rule-based decision support derived from the calculations above. "
        "It is **not investment advice** and does not account for objectives, tax situation, "
        "or time horizon. All figures depend on the selected period and Yahoo Finance data quality."
    )

    st.divider()
    st.subheader("Export")

    md_lines = [
        f"# Consulting Diagnostic Report — {datetime.now():%Y-%m-%d}",
        "",
        f"Period: {c['period_label']} · Benchmark: {c['bench_label']} · "
        f"Risk-free: {c['risk_free']:.0%}",
        "",
        "## A. Executive Summary",
        "",
    ]
    for b in bullets:
        md_lines.append(f"- {b}")
    md_lines += ["", "## B. Performance Diagnosis", ""]
    if not c["contrib"].empty:
        best = c["contrib"]["P/L"].idxmax()
        worst = c["contrib"]["P/L"].idxmin()
        md_lines.append(f"- Best: {best} ({c['contrib'].loc[best, 'P/L']:+,.2f})")
        md_lines.append(f"- Worst: {worst} ({c['contrib'].loc[worst, 'P/L']:+,.2f})")
    md_lines += ["", "## C. Risk Assessment", ""]
    md_lines.append(f"- Annualized volatility: {c['ann_vol']:.1%}")
    md_lines.append(f"- Max drawdown: {c['mdd']:.1%}")
    md_lines.append(f"- VaR 95%: {c['var_95']:.2%}")
    md_lines.append(f"- CVaR 95%: {c['cvar_95']:.2%}")
    md_lines += ["", "## D. Actionable Insights", ""]
    for i, ins in enumerate(insights[:5], 1):
        md_lines.append(f"{i}. {ins.replace('**', '')}")
    md_lines += [
        "", "## Limitations", "",
        "- Yahoo Finance data may be delayed or missing.",
        "- Benchmark alignment uses an inner join on dates.",
        "- No FX adjustment; returns in each instrument's currency.",
        "- Not investment advice.",
    ]

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "📄 Download report (Markdown)",
            data="\n".join(md_lines),
            file_name="portfolio_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with col_dl2:
        csv = pd.DataFrame(
            [{"section": "A. Executive Summary", "content": "\n".join(bullets)}]
            + [
                {"section": "D. Actionable Insight " + str(i + 1), "content": ins}
                for i, ins in enumerate(insights[:5])
            ]
        )
        st.download_button(
            "📊 Download report (CSV)",
            data=csv.to_csv(index=False),
            file_name="portfolio_report.csv",
            mime="text/csv",
            use_container_width=True,
        )


# --------------------------------------------------------------------------
# Route to selected page
# --------------------------------------------------------------------------
PAGES = {
    "Portfolio Overview": page_overview,
    "Performance Analytics": page_performance,
    "Risk & Diversification": page_risk,
    "Scenario Simulator": page_scenario,
    "Consulting Report": page_report,
}
PAGES[page](ctx)