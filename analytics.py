"""Financial analytics for the mini stock portfolio dashboard.

All return / risk calculations assume 252 trading days per year.
No market data is ever fabricated: every number derives from the price
frame passed in by the caller.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# Price handling
# --------------------------------------------------------------------------
def prepare_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Clean an adjusted-close price frame.

    * drops tickers that returned no data at all
    * forward-fills isolated missing observations (never back-fills, which
      would introduce look-ahead bias)
    * trims the frame to the first date on which *every* remaining ticker
      has data, so the portfolio value series has no leading NaNs
    """
    if prices is None or prices.empty:
        return pd.DataFrame()

    prices = prices.dropna(axis=1, how="all").sort_index()
    if prices.empty:
        return pd.DataFrame()

    prices = prices.ffill()

    first_dates = [
        d for d in (prices[c].first_valid_index() for c in prices.columns)
        if d is not None
    ]
    if not first_dates:
        return pd.DataFrame()

    start = max(first_dates)
    prices = prices.loc[start:].dropna(axis=1, how="all")
    return prices


def portfolio_value_series(prices: pd.DataFrame, shares: pd.Series) -> pd.Series:
    """Market value of the portfolio over time (constant share counts).

    Because the value series uses each day's actual prices, the implicit
    asset weights drift with the market — i.e. actual portfolio weights.
    """
    prices = prepare_prices(prices)
    if prices.empty:
        return pd.Series(dtype=float)

    weights = shares.reindex(prices.columns).fillna(0.0).astype(float)
    return (prices * weights).sum(axis=1)


def latest_value(prices: pd.DataFrame, shares: pd.Series) -> float:
    values = portfolio_value_series(prices, shares)
    return float(values.iloc[-1]) if not values.empty else 0.0


def allocation(prices: pd.DataFrame, shares: pd.Series) -> pd.Series:
    """Current market value per ticker (used for the donut chart)."""
    prices = prepare_prices(prices)
    if prices.empty:
        return pd.Series(dtype=float)

    weights = shares.reindex(prices.columns).fillna(0.0).astype(float)
    values = (prices.iloc[-1] * weights).astype(float)
    return values[values > 0]


def normalized_performance(prices: pd.DataFrame, base: float = 100.0) -> pd.DataFrame:
    """Each ticker indexed to `base` on the first common date."""
    prices = prepare_prices(prices)
    if prices.empty:
        return pd.DataFrame()
    return prices.divide(prices.iloc[0]).multiply(base)


# --------------------------------------------------------------------------
# Return / risk metrics
# --------------------------------------------------------------------------
def daily_returns(series: pd.Series) -> pd.Series:
    """Simple daily percentage returns, infinite values removed."""
    if series is None or len(series) < 2:
        return pd.Series(dtype=float)
    return (
        series.pct_change()
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


def total_invested(shares: pd.Series, purchase_prices: pd.Series) -> float:
    return float((shares * purchase_prices).sum())


def annualized_return(returns: pd.Series) -> float:
    """Geometric annualized return from daily returns (252 trading days)."""
    returns = pd.Series(returns).dropna()
    n = len(returns)
    if n < 2:
        return float("nan")

    growth = float((1.0 + returns).prod())
    if growth <= 0:
        return float("nan")

    years = n / TRADING_DAYS
    return growth ** (1.0 / years) - 1.0


def annualized_volatility(returns: pd.Series) -> float:
    returns = pd.Series(returns).dropna()
    if len(returns) < 2:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.06) -> float:
    """(Annualized return - risk-free rate) / annualized volatility."""
    ann_return = annualized_return(returns)
    ann_vol = annualized_volatility(returns)

    if not np.isfinite(ann_return) or not np.isfinite(ann_vol):
        return float("nan")
    if ann_vol <= 1e-12:                      # zero-volatility edge case
        return float("nan")

    return (ann_return - risk_free_rate) / ann_vol


def drawdown_series(values: pd.Series) -> pd.Series:
    """Drawdown vs. the running historical peak (always <= 0)."""
    if values is None or values.empty:
        return pd.Series(dtype=float)
    running_peak = values.cummax()
    return values / running_peak - 1.0


def max_drawdown(values: pd.Series) -> float:
    dd = drawdown_series(values)
    return float(dd.min()) if not dd.empty else float("nan")


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def benchmark_comparison(
    portfolio_returns: pd.Series,
    benchmark_prices: pd.Series | pd.DataFrame,
) -> pd.DataFrame:
    """Align portfolio and benchmark daily returns on common dates only.

    The inner join drops dates on which one side has no observation
    (e.g. different exchange holidays), so missing data is never
    treated as a zero return.
    """
    if portfolio_returns is None or len(portfolio_returns) == 0:
        return pd.DataFrame()
    if benchmark_prices is None or len(benchmark_prices) < 2:
        return pd.DataFrame()

    if isinstance(benchmark_prices, pd.DataFrame):
        benchmark_prices = benchmark_prices.iloc[:, 0]

    bench = daily_returns(benchmark_prices)

    combined = pd.concat(
        [portfolio_returns.rename("Portfolio"), bench.rename("Benchmark")],
        axis=1,
        join="inner",
    ).dropna()

    return combined


def cumulative_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if returns is None or returns.empty:
        return pd.DataFrame()
    return (1.0 + returns).cumprod() - 1.0

# --------------------------------------------------------------------------
# Consulting-style analytics
# --------------------------------------------------------------------------
def concentration_metrics(alloc: pd.Series) -> dict:
    """HHI (Herfindahl index), effective number of holdings, top-1 / top-3 weights."""
    if alloc is None or alloc.empty:
        return {}
    w = alloc / alloc.sum()
    hhi = float((w ** 2).sum())
    return {
        "hhi": hhi,
        "effective_n": 1.0 / hhi if hhi > 0 else float("nan"),
        "top1": float(w.nlargest(1).iloc[0]),
        "top3": float(w.nlargest(min(3, len(w))).sum()),
    }


def contribution_table(
    prices: pd.DataFrame,
    shares: pd.Series,
    buy_prices: pd.Series,
) -> pd.DataFrame:
    """Per-ticker P/L and each ticker's share of the total portfolio P/L."""
    prices = prepare_prices(prices)
    if prices.empty:
        return pd.DataFrame()

    cols = prices.columns
    s = shares.reindex(cols).fillna(0.0).astype(float)
    b = buy_prices.reindex(cols).fillna(0.0).astype(float)

    end_val = prices.iloc[-1] * s
    cost = b * s
    pnl = end_val - cost
    total_pnl = float(pnl.sum())

    if abs(total_pnl) < 1e-9:
        share = pd.Series(0.0, index=cols)
    else:
        share = pnl / total_pnl

    return pd.DataFrame(
        {"Value": end_val, "Cost": cost, "P/L": pnl, "Share of P/L": share}
    ).sort_values("Value", ascending=False)


def beta(port_returns: pd.Series, bench_returns: pd.Series) -> float:
    """OLS slope of portfolio returns on benchmark returns (inner-joined)."""
    combined = pd.concat(
        [port_returns.rename("p"), bench_returns.rename("b")],
        axis=1, join="inner",
    ).dropna()
    if len(combined) < 20:                     # insufficient observations
        return float("nan")
    var = combined["b"].var(ddof=1)
    if not np.isfinite(var) or var <= 1e-12:   # zero-volatility benchmark
        return float("nan")
    return float(combined["p"].cov(combined["b"]) / var)

def rebalancing_table(alloc: pd.Series, band: float = 0.02) -> pd.DataFrame:
    """Compare current weights to an equal-weight target."""
    if alloc is None or alloc.empty:
        return pd.DataFrame()
    w = alloc / alloc.sum()
    target = pd.Series(1.0 / len(w), index=w.index)
    drift = w - target
    action = np.where(drift > band, "Trim", np.where(drift < -band, "Add", "Hold"))
    return pd.DataFrame(
        {"Current Weight": w, "Target Weight": target, "Drift": drift, "Action": action}
    ).sort_values("Current Weight", ascending=False)


def scenario_table(
    portfolio_value: float,
    beta_vs_bench: float,
    shocks=(-0.20, -0.10, -0.05, 0.05, 0.10, 0.20),
) -> pd.DataFrame:
    """Rough stress test: shock × beta applied to current value."""
    if not np.isfinite(beta_vs_bench) or not np.isfinite(portfolio_value):
        return pd.DataFrame()
    rows = [
        {
            "Benchmark shock": f"{s:+.0%}",
            "Implied portfolio move": f"{s * beta_vs_bench:+.1%}",
            "Implied value": portfolio_value * (1 + s * beta_vs_bench),
        }
        for s in shocks
    ]
    return pd.DataFrame(rows)


def risk_profile(ann_vol: float, beta_vs_bench: float) -> str:
    """Communication shorthand — not a suitability assessment."""
    if not np.isfinite(ann_vol):
        return "Unknown"
    if ann_vol < 0.12:
        base = "Conservative"
    elif ann_vol < 0.20:
        base = "Moderate"
    else:
        base = "Aggressive"
    if np.isfinite(beta_vs_bench) and beta_vs_bench > 1.2 and base == "Moderate":
        base = "Aggressive"
    return base

# --------------------------------------------------------------------------
# Additional analytics for the multi-page version
# --------------------------------------------------------------------------
def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.06) -> float:
    """(Annualized return - rf) / annualized downside deviation."""
    returns = pd.Series(returns).dropna()
    if len(returns) < 2:
        return float("nan")
    ann_return = annualized_return(returns)
    if not np.isfinite(ann_return):
        return float("nan")
    daily_rf = risk_free_rate / TRADING_DAYS
    downside = (returns - daily_rf).clip(upper=0.0)
    dd = float(downside.std(ddof=1))
    if not np.isfinite(dd) or dd <= 1e-12:
        return float("nan")
    ann_dd = dd * np.sqrt(TRADING_DAYS)
    return (ann_return - risk_free_rate) / ann_dd


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical VaR (positive number = loss at `confidence`)."""
    returns = pd.Series(returns).dropna()
    if len(returns) < 20:
        return float("nan")
    return float(-np.percentile(returns, (1.0 - confidence) * 100.0))


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Mean of losses beyond VaR (positive number = loss)."""
    returns = pd.Series(returns).dropna()
    if len(returns) < 20:
        return float("nan")
    cutoff = np.percentile(returns, (1.0 - confidence) * 100.0)
    tail = returns[returns <= cutoff]
    if len(tail) == 0:
        return float("nan")
    return float(-tail.mean())


def correlation_matrix(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prepare_prices(prices)
    if prices.empty or len(prices.columns) < 2:
        return pd.DataFrame()
    returns = prices.pct_change().dropna()
    if returns.empty:
        return pd.DataFrame()
    return returns.corr()


def risk_contribution(prices: pd.DataFrame, shares: pd.Series) -> pd.DataFrame:
    """Each asset's % contribution to total portfolio variance."""
    prices = prepare_prices(prices)
    if prices.empty:
        return pd.DataFrame()
    returns = prices.pct_change().dropna()
    if returns.empty:
        return pd.DataFrame()
    weights = shares.reindex(prices.columns).fillna(0.0).astype(float)
    total = float(weights.sum())
    if total <= 0:
        return pd.DataFrame()
    w = (weights / total).values
    cov = returns.cov().values * TRADING_DAYS
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        return pd.DataFrame()
    contrib = w * (cov @ w)
    pct = contrib / port_var
    return pd.DataFrame(
        {"Weight": w, "Risk Contribution": pct},
        index=weights.index,
    ).sort_values("Risk Contribution", ascending=False)


def alpha(port_returns, bench_returns, risk_free_rate: float = 0.06) -> float:
    """Jensen's alpha = Rp - (rf + beta * (Rm - rf))."""
    beta_val = beta(port_returns, bench_returns)
    if not np.isfinite(beta_val):
        return float("nan")
    combined = pd.concat(
        [port_returns.rename("p"), bench_returns.rename("b")],
        axis=1, join="inner",
    ).dropna()
    if len(combined) < 20:
        return float("nan")
    p_ann = annualized_return(combined["p"])
    b_ann = annualized_return(combined["b"])
    if not np.isfinite(p_ann) or not np.isfinite(b_ann):
        return float("nan")
    return p_ann - (risk_free_rate + beta_val * (b_ann - risk_free_rate))


def scenario_per_stock(
    current_value: float,
    alloc: pd.Series,
    shocks: dict[str, float],
) -> pd.DataFrame:
    """Apply per-stock % shocks. Returns per-stock breakdown."""
    if alloc is None or alloc.empty:
        return pd.DataFrame()
    w = alloc / alloc.sum()
    rows = []
    for ticker, weight in w.items():
        shock = float(shocks.get(ticker, 0.0))
        cur_val = current_value * float(weight)
        new_val = cur_val * (1 + shock)
        rows.append({
            "Ticker": ticker,
            "Weight %": float(weight) * 100,
            "Shock %": shock * 100,
            "Current": cur_val,
            "Simulated": new_val,
            "Delta": new_val - cur_val,
        })
    return pd.DataFrame(rows)

def efficient_frontier(
    prices: pd.DataFrame,
    n_portfolios: int = 2000,
    seed: int = 42,
    risk_free_rate: float = 0.06,
) -> pd.DataFrame:
    """Random long-only weight simulation. Returns DataFrame[Volatility, Return, Sharpe]."""
    prices = prepare_prices(prices)
    if prices.empty or len(prices.columns) < 2:
        return pd.DataFrame()
    returns = prices.pct_change().dropna()
    if len(returns) < 20:
        return pd.DataFrame()

    mean_ann = returns.mean().values * TRADING_DAYS
    cov_ann = returns.cov().values * TRADING_DAYS
    n = len(mean_ann)

    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(n), size=n_portfolios)

    port_ret = W @ mean_ann
    port_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov_ann, W))

    out = pd.DataFrame({"Volatility": port_vol, "Return": port_ret})
    out["Sharpe"] = (out["Return"] - risk_free_rate) / out["Volatility"].replace(0, np.nan)
    return out

def monte_carlo_projection(
    returns: pd.Series,
    initial_value: float,
    days: int = 252,
    n_sims: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap-based projection. Returns DataFrame[days x n_sims]."""
    returns = pd.Series(returns).dropna()
    if len(returns) < 20 or initial_value <= 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    sampled = rng.choice(returns.values, size=(days, n_sims), replace=True)
    paths = initial_value * np.cumprod(1 + sampled, axis=0)
    return pd.DataFrame(paths)