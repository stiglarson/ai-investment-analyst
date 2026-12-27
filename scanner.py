import io
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf


def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    table = pd.read_html(io.StringIO(resp.text))[0]
    return [t.replace(".", "-") for t in table["Symbol"].tolist()]


def safe_series(df, row_names):
    if df is None or df.empty:
        return None
    for name in row_names:
        if name in df.index:
            s = df.loc[name].dropna()
            if not s.empty:
                return s
    return None


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty and pd.notna(rsi.iloc[-1]) else np.nan


def analyze_deep(ticker: str):
    t = yf.Ticker(ticker)
    info = t.info or {}
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if not price or price <= 0:
        return None
    price = float(price)

    inc = t.income_stmt
    cf = t.cashflow
    bs = t.balance_sheet

    # --- 1. 4-YEAR FINANCIALS & ANTI-TRAP CHECKS ---
    rev = safe_series(inc, ["Total Revenue", "Operating Revenue"])
    net_inc = safe_series(inc, ["Net Income", "Net Income Common Stockholders"])
    fcf_series = safe_series(cf, ["Free Cash Flow"])
    ocf_series = safe_series(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    shares = safe_series(inc, ["Diluted Average Shares", "Basic Average Shares"])

    rev_cagr = np.nan
    if rev is not None and len(rev) >= 2:
        rev_s = rev.sort_index()
        years = max(1, len(rev_s) - 1)
        if rev_s.iloc[0] > 0 and rev_s.iloc[-1] > 0:
            rev_cagr = ((rev_s.iloc[-1] / rev_s.iloc[0]) ** (1 / years) - 1) * 100

    margin_trend = np.nan
    if rev is not None and net_inc is not None:
        common = rev.index.intersection(net_inc.index).sort_values()
        if len(common) >= 2 and rev[common[0]] and rev[common[-1]]:
            m_old = (net_inc[common[0]] / rev[common[0]]) * 100
            m_new = (net_inc[common[-1]] / rev[common[-1]]) * 100
            margin_trend = m_new - m_old

    fcf_pos_ratio = (fcf_series > 0).mean() * 100 if (fcf_series is not None and len(fcf_series) >= 1) else np.nan

    share_change_pct = np.nan
    if shares is not None and len(shares) >= 2:
        sh_s = shares.sort_index()
        if sh_s.iloc[0] > 0:
            share_change_pct = ((sh_s.iloc[-1] / sh_s.iloc[0]) - 1) * 100

    ni_losses = int((net_inc.iloc[:4] <= 0).sum()) if net_
