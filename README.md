# Financial Portfolio Intelligence & Decision Analytics Platform

A multi-page Streamlit app that combines **portfolio management**, **quantitative
analytics**, and **consulting-style decision support** in a single deployable
Python project. Data (users + portfolios) persists via **MongoDB Atlas**.

## Features

- **Authentication** — signup/login backed by MongoDB (PBKDF2 hashing)
- **Portfolio management** — add/edit/remove holdings with live ticker search; saved to MongoDB
- **Five pages**:
  1. **Portfolio Overview** — KPIs, performance chart, allocation donut, contribution bar, rebalancing table
  2. **Performance Analytics** — CAGR, volatility, Sharpe, Sortino, beta, alpha, VaR, CVaR, scorecard vs benchmark
  3. **Risk & Diversification** — correlation heatmap, risk contribution, concentration metrics, high-correlation warnings
  4. **Scenario Simulator** — market shocks (via beta) and per-stock shocks with combined impact
  5. **Consulting Report** — Executive Summary / Performance Diagnosis / Risk Assessment / Actionable Insights + Markdown & CSV export

## Technology

Python 3.11+ · Streamlit · Pandas · NumPy · yfinance · Plotly · PyMongo · python-dotenv

## MongoDB Atlas setup

1. Create a free cluster at <https://cloud.mongodb.com>.
2. Create a database user (note the username and password).
3. Network access → allow `0.0.0.0/0` (required for Streamlit Cloud).
4. Copy the connection string: `mongodb+srv://USER:PASS@cluster0xxx.mongodb.net/?retryWrites=true&w=majority`.
5. The app auto-creates database `portfolio_analytics` with collections `users` and `portfolios` and unique indexes on `username`.

### Local secrets

Create `.streamlit/secrets.toml`:

```toml
MONGODB_URI = "mongodb+srv://USER:PASS@cluster0xxx.mongodb.net/?retryWrites=true&w=majority"