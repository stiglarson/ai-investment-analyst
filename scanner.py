import io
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
    # Yahoo Finance uses hyphens instead of dots (e.g., BRK-B)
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


def analyze_deep(ticker: str):
    t = yf.Ticker(ticker)
    info = t.info or {}
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if not price:
        return None

    # 1. Multi-year Financial Statements
    inc = t.income_stmt
    cf = t.cashflow

    # 3-Year Revenue CAGR
    rev_cagr = np.nan
    rev = safe_series(inc, ["Total Revenue", "Operating Revenue"])
    if rev is not None and len(rev) >= 2:
        rev_sorted = rev.sort_index()
        start_val, end_val = rev_sorted.iloc[0], rev_sorted.iloc[-1]
        years = max(1, len(rev_sorted) - 1)
        if start_val > 0 and end_val > 0:
            rev_cagr = ((end_val / start_val) ** (1 / years) - 1) * 100

    # Profit Margin Trend (Latest vs Oldest available year)
    margin_trend = np.nan
    net_inc = safe_series(inc, ["Net Income", "Net Income Common Stockholders"])
    if rev is not None and net_inc is not None:
        common = rev.index.intersection(net_inc.index).sort_values()
        if len(common) >= 2:
            m_old = (net_inc[common[0]] / rev[common[0]]) * 100 if rev[common[0]] else np.nan
            m_new = (net_inc[common[-1]] / rev[common[-1]]) * 100 if rev[common[-1]] else np.nan
            if pd.notna(m_old) and pd.notna(m_new):
                margin_trend = m_new - m_old

    # Free Cash Flow Consistency (% of recent years with positive FCF)
    fcf_pos_ratio = np.nan
    fcf_series = safe_series(cf, ["Free Cash Flow"])
    if fcf_series is not None and len(fcf_series) >= 1:
        fcf_pos_ratio = (fcf_series > 0).mean() * 100

    # Share Dilution / Buyback % (Negative = buying back shares = good)
    share_change_pct = np.nan
    shares = safe_series(inc, ["Diluted Average Shares", "Basic Average Shares"])
    if shares is not None and len(shares) >= 2:
        sh_sorted = shares.sort_index()
        if sh_sorted.iloc[0] > 0:
            share_change_pct = ((sh_sorted.iloc[-1] / sh_sorted.iloc[0]) - 1) * 100

    # 2. 1-Year Price Performance & Volatility
    ret_1y = np.nan
    vol_1y = np.nan
    try:
        hist = t.history(period="1y")["Close"].dropna()
        if len(hist) > 20:
            ret_1y = ((hist.iloc[-1] / hist.iloc[0]) - 1) * 100
            vol_1y = hist.pct_change().dropna().std() * np.sqrt(252) * 100
    except Exception:
        pass

    fcf = info.get("freeCashflow")
    mcap = info.get("marketCap")
    fcf_yield = (fcf / mcap) * 100 if (fcf and mcap and mcap > 0) else np.nan

    return {
        "Ticker": ticker,
        "Name": info.get("shortName", ticker),
        "Sector": info.get("sector", "Other"),
        "Price": round(float(price), 2),
        "Fwd_PE": round(info["forwardPE"], 2) if info.get("forwardPE") else np.nan,
        "Rev_Growth_YoY": round(info["revenueGrowth"] * 100, 1) if info.get("revenueGrowth") is not None else np.nan,
        "Rev_CAGR_3Y": round(rev_cagr, 1) if pd.notna(rev_cagr) else np.nan,
        "Profit_Margin": round(info["profitMargins"] * 100, 1) if info.get("profitMargins") is not None else np.nan,
        "Margin_Trend_3Y": round(margin_trend, 1) if pd.notna(margin_trend) else np.nan,
        "ROE": round(info["returnOnEquity"] * 100, 1) if info.get("returnOnEquity") is not None else np.nan,
        "Debt_to_Equity": round(info["debtToEquity"], 1) if info.get("debtToEquity") is not None else np.nan,
        "FCF_Yield": round(fcf_yield, 2) if pd.notna(fcf_yield) else np.nan,
        "FCF_Consistency": round(fcf_pos_ratio, 0) if pd.notna(fcf_pos_ratio) else np.nan,
        "Share_Change_3Y": round(share_change_pct, 1) if pd.notna(share_change_pct) else np.nan,
        "Return_1Y": round(ret_1y, 1) if pd.notna(ret_1y) else np.nan,
        "Volatility_1Y": round(vol_1y, 1) if pd.notna(vol_1y) else np.nan,
    }


def sector_pct(df, col, ascending=True):
    """Grades each stock 0-100 against peers in its own sector."""
    ranked = df.groupby("Sector")[col].rank(pct=True, ascending=ascending) * 100
    return ranked.fillna(50.0)


def main():
    tickers = get_sp500_tickers()
    print(f"Scanning {len(tickers)} S&P 500 stocks...")
    rows = []

    for i, sym in enumerate(tickers, 1):
        try:
            res = analyze_deep(sym)
            if res:
                rows.append(res)
        except Exception as e:
            print(f"[{i}/{len(tickers)}] Skipped {sym}: {e}")
        if i % 25 == 0:
            print(f"Progress: {i}/{len(tickers)} processed ({len(rows)} valid)")
        time.sleep(0.25)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No stock data collected.")

    # Sector-Relative 4-Pillar Scoring (0-100)
    df["Quality"] = (
        sector_pct(df, "Profit_Margin", ascending=True) * 0.40
        + sector_pct(df, "ROE", ascending=True) * 0.35
        + sector_pct(df, "Margin_Trend_3Y", ascending=True) * 0.25
    ).round(0).astype(int)

    df["Growth"] = (
        sector_pct(df, "Rev_CAGR_3Y", ascending=True) * 0.60
        + sector_pct(df, "Rev_Growth_YoY", ascending=True) * 0.40
    ).round(0).astype(int)

    df["Health"] = (
        sector_pct(df, "Debt_to_Equity", ascending=False) * 0.45
        + sector_pct(df, "FCF_Consistency", ascending=True) * 0.35
        + sector_pct(df, "Share_Change_3Y", ascending=False) * 0.20
    ).round(0).astype(int)

    df["Valuation"] = (
        sector_pct(df, "Fwd_PE", ascending=False) * 0.60
        + sector_pct(df, "FCF_Yield", ascending=True) * 0.40
    ).round(0).astype(int)

    df["Overall"] = ((df["Quality"] + df["Growth"] + df["Health"] + df["Valuation"]) / 4).round(0).astype(int)

    df["Verdict"] = df["Overall"].apply(
        lambda s: "STRONG BUY / CORE" if s >= 75
        else "ACCUMULATE / WATCHLIST" if s >= 60
        else "HOLD / FAIRLY VALUED" if s >= 45
        else "AVOID / HIGH RISK"
    )
    df["Last_Updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    df = df.sort_values(by="Overall", ascending=False).reset_index(drop=True)
    df.to_csv("market_rankings.csv", index=False)
    print(f"Saved {len(df)} ranked stocks to market_rankings.csv")


if __name__ == "__main__":
    main()
