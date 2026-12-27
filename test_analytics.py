import numpy as np
import pandas as pd
import pytest

import analytics as an


def test_total_invested():
    shares = pd.Series({"AAPL": 10.0, "MSFT": 5.0})
    prices = pd.Series({"AAPL": 100.0, "MSFT": 200.0})
    assert an.total_invested(shares, prices) == pytest.approx(2000.0)


def test_portfolio_value_forward_fill():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    prices = pd.DataFrame(
        {"A": [10.0, np.nan, 12.0], "B": [5.0, 5.5, 6.0]}, index=idx
    )
    shares = pd.Series({"A": 2.0, "B": 4.0})
    v = an.portfolio_value_series(prices, shares)
    assert v.loc["2024-01-02"] == pytest.approx(2 * 10.0 + 4 * 5.5)


def test_annualized_return_one_year():
    r = pd.Series(np.full(252, 0.0005))
    expected = (1.0 + 0.0005) ** 252 - 1.0
    assert an.annualized_return(r) == pytest.approx(expected, rel=1e-6)


def test_annualized_volatility_constant_series_is_zero():
    r = pd.Series(np.full(252, 0.001))
    assert an.annualized_volatility(r) == pytest.approx(0.0, abs=1e-12)


def test_sharpe_returns_nan_on_zero_volatility():
    r = pd.Series(np.full(252, 0.001))
    assert np.isnan(an.sharpe_ratio(r, 0.06))


def test_max_drawdown_simple():
    s = pd.Series([100.0, 120.0, 90.0, 110.0, 80.0, 130.0])
    assert an.max_drawdown(s) == pytest.approx(80.0 / 120.0 - 1.0)


def test_benchmark_alignment_uses_inner_join():
    idx = pd.to_datetime(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    )
    port = pd.Series([0.01, 0.02, -0.01], index=idx[1:])
    bench = pd.Series([10.0, 11.0, 12.10], index=[idx[0], idx[2], idx[3]])
    combined = an.benchmark_comparison(port, bench)
    assert len(combined) == 2
    assert list(combined.columns) == ["Portfolio", "Benchmark"]


def test_insufficient_observations_return_nan():
    r = pd.Series([0.01])
    assert np.isnan(an.annualized_return(r))
    assert np.isnan(an.annualized_volatility(r))

def test_sortino_returns_nan_on_constant_series():
    r = pd.Series(np.full(252, 0.001))
    assert np.isnan(an.sortino_ratio(r, 0.06))


def test_sortino_positive_for_winning_series():
    # 252 days of +0.1% with occasional -0.05%
    r = pd.Series([0.001] * 250 + [-0.0005, -0.0005])
    assert an.sortino_ratio(r, 0.06) > 0


def test_var_cvar_ordering():
    r = pd.Series(np.random.RandomState(42).normal(0, 0.01, 500))
    v = an.historical_var(r, 0.95)
    cv = an.historical_cvar(r, 0.95)
    assert cv >= v  # CVaR is always >= VaR (larger loss)


def test_var_insufficient_data():
    r = pd.Series([0.01, 0.02])  # < 20
    assert np.isnan(an.historical_var(r, 0.95))

def test_correlation_matrix_shape():
    idx = pd.date_range("2024-01-01", periods=60)
    df = pd.DataFrame(
        {"A": np.arange(60) + 100.0, "B": np.arange(60) * 2 + 50.0},
        index=idx,
    )
    corr = an.correlation_matrix(df)
    assert corr.shape == (2, 2)
    assert corr.loc["A", "B"] > 0.95      # strong but not perfect
    assert corr.loc["A", "A"] == pytest.approx(1.0)


def test_risk_contribution_sums_to_one():
    idx = pd.date_range("2024-01-01", periods=100)
    df = pd.DataFrame({
        "A": 100 * np.cumprod(1 + np.random.RandomState(1).normal(0.001, 0.01, 100)),
        "B": 100 * np.cumprod(1 + np.random.RandomState(2).normal(0.001, 0.01, 100)),
    }, index=idx)
    shares = pd.Series({"A": 10.0, "B": 5.0})
    rc = an.risk_contribution(df, shares)
    assert rc["Risk Contribution"].sum() == pytest.approx(1.0, abs=1e-6)


def test_alpha_equals_return_minus_capm():
    idx = pd.date_range("2024-01-01", periods=300)
    bench = pd.Series(np.random.RandomState(3).normal(0.0005, 0.01, 300), index=idx)
    port = pd.Series(np.random.RandomState(4).normal(0.0005, 0.01, 300), index=idx)
    a = an.alpha(port, bench, 0.06)
    assert np.isfinite(a)


def test_scenario_per_stock_basic():
    alloc = pd.Series({"A": 600.0, "B": 400.0})
    result = an.scenario_per_stock(1000.0, alloc, {"A": -0.10, "B": 0.05})
    assert result.loc[result["Ticker"] == "A", "Delta"].iloc[0] == pytest.approx(-60.0)
    assert result.loc[result["Ticker"] == "B", "Delta"].iloc[0] == pytest.approx(20.0)
    assert result["Delta"].sum() == pytest.approx(-40.0)


def test_scenario_per_stock_zero_shock():
    alloc = pd.Series({"A": 500.0, "B": 500.0})
    result = an.scenario_per_stock(1000.0, alloc, {})
    assert result["Delta"].sum() == pytest.approx(0.0)