"""yfinance integration and caching."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

import pandas as pd
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=300, show_spinner=False)
def search_tickers(query: str) -> list[dict]:
    if not query or len(query.strip()) < 1:
        return []
    url = (
        "https://query1.finance.yahoo.com/v1/finance/search?"
        + urllib.parse.urlencode({"q": query.strip(), "quotesCount": 8, "newsCount": 0})
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        return []
    out = []
    for q in data.get("quotes", []):
        sym = q.get("symbol")
        if not sym:
            continue
        out.append({
            "symbol": sym,
            "name": q.get("shortname") or q.get("longname") or "",
            "exchange": q.get("exchange") or q.get("exchDisp") or "",
        })
    return out


@st.cache_data(ttl=600, show_spinner=False)
def fetch_close(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    try:
        raw = yf.download(
            list(tickers), period=period, auto_adjust=True,
            progress=False, threads=True,
        )
    except Exception:
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = [tickers[0]]

    close = close.dropna(axis=1, how="all")
    if close.empty:
        return pd.DataFrame()

    idx = pd.to_datetime(close.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    close.index = idx
    return close


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_sector(ticker: str) -> str:
    try:
        info = yf.Ticker(ticker).info
        return info.get("sector") or "Unknown"
    except Exception:
        return "Unknown"


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_sectors(tickers: tuple[str, ...]) -> dict[str, str]:
    return {t: fetch_sector(t) for t in tickers}