import io
import json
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

    ni_losses = int((net_inc.iloc[:4] <= 0).sum()) if net_inc is not None else 0
    fcf_losses = int((fcf_series.iloc[:4] <= 0).sum()) if fcf_series is not None else 0
    loss_years = max(ni_losses, fcf_losses)

    # --- 2. ACCOUNTING RED-FLAG DETECTOR ---
    cash_conversion = np.nan
    if ocf_series is not None and net_inc is not None and len(ocf_series) > 0 and len(net_inc) > 0:
        if float(net_inc.iloc[0]) > 0:
            cash_conversion = np.clip(float(ocf_series.iloc[0]) / float(net_inc.iloc[0]), -2.0, 5.0)

    ebit = safe_series(inc, ["EBIT", "Operating Income"])
    int_exp = safe_series(inc, ["Interest Expense", "Interest Expense Non Operating"])
    interest_cov = np.nan
    if ebit is not None and int_exp is not None and len(ebit) > 0 and len(int_exp) > 0:
        ie = abs(float(int_exp.iloc[0]))
        if ie > 0:
            interest_cov = np.clip(float(ebit.iloc[0]) / ie, -10.0, 100.0)

    # --- 3. TRUE ROIC ---
    roic = np.nan
    debt_s = safe_series(bs, ["Total Debt"])
    equity_s = safe_series(bs, ["Stockholders Equity", "Common Stock Equity"])
    cash_s = safe_series(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])

    if ebit is not None and equity_s is not None:
        latest_ebit = float(ebit.iloc[0])
        latest_debt = float(debt_s.iloc[0]) if debt_s is not None else 0.0
        latest_eq = float(equity_s.iloc[0])
        latest_cash = float(cash_s.iloc[0]) if cash_s is not None else 0.0
        invested_cap = latest_debt + latest_eq - latest_cash
        if invested_cap > 0:
            roic = ((latest_ebit * 0.79) / invested_cap) * 100
    if pd.isna(roic) and info.get("returnOnEquity") is not None:
        roic = info["returnOnEquity"] * 100

    # --- 4. AUTOMATED DCF FAIR VALUE & MARGIN OF SAFETY ---
    fair_value = np.nan
    margin_of_safety = np.nan
    shares_out = info.get("sharesOutstanding")
    norm_fcf = float(fcf_series.iloc[:4].median()) if (fcf_series is not None and len(fcf_series) >= 1) else info.get("freeCashflow")

    if norm_fcf and norm_fcf > 0 and shares_out and shares_out > 0:
        g = np.clip((rev_cagr / 100) if pd.notna(rev_cagr) else 0.06, 0.02, 0.18)
        r, tg = 0.10, 0.025
        pv_fcf = sum(norm_fcf * ((1 + g) ** yr) / ((1 + r) ** yr) for yr in range(1, 6))
        term_val = (norm_fcf * ((1 + g) ** 5) * (1 + tg)) / (r - tg)
        ev = pv_fcf + (term_val / ((1 + r) ** 5))
        latest_cash = float(cash_s.iloc[0]) if cash_s is not None else 0.0
        latest_debt = float(debt_s.iloc[0]) if debt_s is not None else 0.0
        eq_val = ev + latest_cash - latest_debt
        if eq_val > 0:
            fair_value = eq_val / shares_out
            margin_of_safety = np.clip(((fair_value - price) / fair_value) * 100, -100, 100)

    # --- 5. MOMENTUM & RISK FILTER ---
    ret_1y = np.nan
    vol_1y = np.nan
    max_dd = np.nan
    rsi_14 = np.nan
    tech_regime = "Unknown"

    try:
        hist = t.history(period="1y")["Close"].dropna()
        if len(hist) > 50:
            ret_1y = ((hist.iloc[-1] / hist.iloc[0]) - 1) * 100
            vol_1y = hist.pct_change().dropna().std() * np.sqrt(252) * 100
            max_dd = ((hist / hist.cummax()) - 1).min() * 100
            rsi_14 = compute_rsi(hist, 14)

            sma50 = float(hist.rolling(50).mean().iloc[-1])
            sma200 = float(hist.rolling(200).mean().iloc[-1]) if len(hist) >= 200 else sma50

            if price > sma50 and sma50 > sma200:
                tech_regime = "Overextended" if (pd.notna(rsi_14) and rsi_14 > 75) else "Healthy Uptrend"
            elif price < sma200 and (pd.notna(rsi_14) and rsi_14 < 35):
                tech_regime = "Oversold Dip"
            elif price < sma50 and price < sma200:
                tech_regime = "Downtrend / Falling Knife"
            else:
                tech_regime = "Consolidating"
    except Exception:
        pass

    fcf = info.get("freeCashflow")
    mcap = info.get("marketCap")
    fcf_yield = (fcf / mcap) * 100 if (fcf and mcap and mcap > 0) else np.nan
    core_eligible = (loss_years == 0) and (pd.isna(vol_1y) or vol_1y < 45)

    return {
        "Ticker": ticker,
        "Name": info.get("shortName", ticker),
        "Sector": info.get("sector", "Other"),
        "Price": round(price, 2),
        "Fair_Value": round(fair_value, 2) if pd.notna(fair_value) else np.nan,
        "Margin_of_Safety": round(margin_of_safety, 1) if pd.notna(margin_of_safety) else np.nan,
        "Fwd_PE": round(info["forwardPE"], 2) if info.get("forwardPE") else np.nan,
        "Rev_Growth_YoY": round(info["revenueGrowth"] * 100, 1) if info.get("revenueGrowth") is not None else np.nan,
        "Rev_CAGR_3Y": round(rev_cagr, 1) if pd.notna(rev_cagr) else np.nan,
        "Profit_Margin": round(info["profitMargins"] * 100, 1) if info.get("profitMargins") is not None else np.nan,
        "Margin_Trend_3Y": round(margin_trend, 1) if pd.notna(margin_trend) else np.nan,
        "ROIC": round(roic, 1) if pd.notna(roic) else np.nan,
        "Debt_to_Equity": round(info["debtToEquity"], 1) if info.get("debtToEquity") is not None else np.nan,
        "FCF_Yield": round(fcf_yield, 2) if pd.notna(fcf_yield) else np.nan,
        "FCF_Consistency": round(fcf_pos_ratio, 0) if pd.notna(fcf_pos_ratio) else np.nan,
        "Cash_Conversion": round(cash_conversion, 2) if pd.notna(cash_conversion) else np.nan,
        "Interest_Coverage": round(interest_cov, 1) if pd.notna(interest_cov) else np.nan,
        "Share_Change_3Y": round(share_change_pct, 1) if pd.notna(share_change_pct) else np.nan,
        "Loss_Years_4Y": loss_years,
        "Core_Eligible": core_eligible,
        "Return_1Y": round(ret_1y, 1) if pd.notna(ret_1y) else np.nan,
        "Volatility_1Y": round(vol_1y, 1) if pd.notna(vol_1y) else np.nan,
        "Max_Drawdown_1Y": round(max_dd, 1) if pd.notna(max_dd) else np.nan,
        "RSI_14": round(rsi_14, 1) if pd.notna(rsi_14) else np.nan,
        "Tech_Regime": tech_regime,
    }


def sector_pct(df, col, ascending=True):
    ranked = df.groupby("Sector")[col].rank(pct=True, ascending=ascending) * 100
    return ranked.fillna(50.0)


def get_live_price(ticker: str, price_map: dict, fallback_prices: dict):
    if ticker in price_map and pd.notna(price_map[ticker]) and price_map[ticker] > 0:
        return float(price_map[ticker])
    try:
        p = float(yf.Ticker(ticker).history(period="5d")["Close"].dropna().iloc[-1])
        if p > 0:
            return p
    except Exception:
        pass
    return float(fallback_prices.get(ticker, 0.0))


def build_equal_weight_holdings(tickers, capital: float, price_map: dict, last_prices: dict):
    valid = [t for t in tickers if get_live_price(t, price_map, last_prices) > 0]
    if not valid:
        return {}
    per_stock = capital / len(valid)
    holdings = {}
    for t in valid:
        p = get_live_price(t, price_map, last_prices)
        holdings[t] = round(per_stock / p, 6)
        last_prices[t] = round(p, 2)
    return holdings


def update_shadow_portfolios(df: pd.DataFrame):
    state_file = "shadow_portfolios.json"
    log_file = "performance_log.csv"
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    current_month = today_str[:7]
    start_capital = 10000.0

    price_map = dict(zip(df["Ticker"], df["Price"]))

    # Get SPY benchmark price
    spy_price = None
    try:
        spy_price = float(yf.Ticker("SPY").history(period="5d")["Close"].dropna().iloc[-1])
    except Exception:
        pass

    state = {}
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                state = json.load(f)
        except Exception:
            state = {}

    if not spy_price or spy_price <= 0:
        spy_price = float(state.get("last_spy_price", 0.0))
    if spy_price <= 0:
        print("Skipping shadow portfolio update: could not fetch SPY price.")
        return

    top5_core_tickers = (
        df[df["Core_Eligible"] == True]
        .sort_values(by="Core_Score", ascending=False)["Ticker"]
        .head(5)
        .tolist()
    )
    top10_overall_tickers = (
        df.sort_values(by="Overall", ascending=False)["Ticker"]
        .head(10)
        .tolist()
    )

    last_prices = state.get("last_prices", {})

    # Initialize on Day 1
    if not state or "spy_shares" not in state:
        core5_holdings = build_equal_weight_holdings(top5_core_tickers, start_capital, price_map, last_prices)
        overall10_holdings = build_equal_weight_holdings(top10_overall_tickers, start_capital, price_map, last_prices)
        state = {
            "start_date": today_str,
            "last_rebalance_month": current_month,
            "start_capital": start_capital,
            "spy_shares": round(start_capital / spy_price, 6),
            "last_spy_price": round(spy_price, 2),
            "core5_holdings": core5_holdings,
            "overall10_holdings": overall10_holdings,
            "last_prices": last_prices,
        }
        core5_val = start_capital
        overall10_val = start_capital
        spy_val = start_capital
    else:
        # Mark-to-market existing holdings
        def mark_to_market(holdings):
            total = 0.0
            for sym, sh in holdings.items():
                p = get_live_price(sym, price_map, last_prices)
                if p > 0:
                    last_prices[sym] = round(p, 2)
                total += sh * p
            return total

        core5_val = mark_to_market(state["core5_holdings"])
        overall10_val = mark_to_market(state["overall10_holdings"])
        spy_val = state["spy_shares"] * spy_price
        state["last_spy_price"] = round(spy_price, 2)

        # Auto-rebalance on the first scan of a new month
        if state.get("last_rebalance_month") != current_month:
            print(f"New month ({current_month}): rebalancing shadow portfolios...")
            state["core5_holdings"] = build_equal_weight_holdings(top5_core_tickers, core5_val, price_map, last_prices)
            state["overall10_holdings"] = build_equal_weight_holdings(top10_overall_tickers, overall10_val, price_map, last_prices)
            state["last_rebalance_month"] = current_month

        state["last_prices"] = last_prices

    with open(state_file, "w") as f:
        json.dump(state, f, indent=2)

    base = float(state.get("start_capital", start_capital))
    core5_ret = round(((core5_val / base) - 1) * 100, 2)
    overall10_ret = round(((overall10_val / base) - 1) * 100, 2)
    spy_ret = round(((spy_val / base) - 1) * 100, 2)

    new_row = {
        "Date": today_str,
        "Top5_Core_Val": round(core5_val, 2),
        "Top5_Core_Ret_Pct": core5_ret,
        "Top10_Overall_Val": round(overall10_val, 2),
        "Top10_Overall_Ret_Pct": overall10_ret,
        "SPY_Val": round(spy_val, 2),
        "SPY_Ret_Pct": spy_ret,
        "Core5_Alpha_Pct": round(core5_ret - spy_ret, 2),
        "Overall10_Alpha_Pct": round(overall10_ret - spy_ret, 2),
        "Top5_Core_Tickers": ", ".join(state["core5_holdings"].keys()),
        "Top10_Overall_Tickers": ", ".join(state["overall10_holdings"].keys()),
    }

    if os.path.exists(log_file):
        log_df = pd.read_csv(log_file)
        # Replace today's row if run multiple times on the same date
        log_df = log_df[log_df["Date"] != today_str]
        log_df = pd.concat([log_df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        log_df = pd.DataFrame([new_row])

    log_df = log_df.sort_values("Date").reset_index(drop=True)
    log_df.to_csv(log_file, index=False)
    print(f"Logged shadow benchmark for {today_str}: Core5={core5_ret:+.2f}%, Overall10={overall10_ret:+.2f}%, SPY={spy_ret:+.2f}%")


def main():
    prev_ranks = {}
    if os.path.exists("market_rankings.csv"):
        try:
            old_df = pd.read_csv("market_rankings.csv")
            if "Ticker" in old_df.columns and "Core_Score" in old_df.columns:
                old_sorted = old_df.sort_values(by="Core_Score", ascending=False).reset_index(drop=True)
                prev_ranks = {row["Ticker"]: idx + 1 for idx, row in old_sorted.iterrows()}
        except Exception:
            pass

    tickers = get_sp500_tickers()
    print(f"Scanning {len(tickers)} S&P 500 stocks (v4 engine)...")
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

    df["Quality"] = (
        sector_pct(df, "ROIC", ascending=True) * 0.45
        + sector_pct(df, "Profit_Margin", ascending=True) * 0.30
        + sector_pct(df, "Margin_Trend_3Y", ascending=True) * 0.25
    ).round(0).astype(int)

    df["Growth"] = (
        sector_pct(df, "Rev_CAGR_3Y", ascending=True) * 0.60
        + sector_pct(df, "Rev_Growth_YoY", ascending=True) * 0.40
    ).round(0).astype(int)

    df["Health"] = (
        sector_pct(df, "Debt_to_Equity", ascending=False) * 0.25
        + sector_pct(df, "FCF_Consistency", ascending=True) * 0.25
        + sector_pct(df, "Cash_Conversion", ascending=True) * 0.20
        + sector_pct(df, "Interest_Coverage", ascending=True) * 0.15
        + sector_pct(df, "Share_Change_3Y", ascending=False) * 0.15
    ).round(0).astype(int)

    df["Valuation"] = (
        sector_pct(df, "Margin_of_Safety", ascending=True) * 0.50
        + sector_pct(df, "Fwd_PE", ascending=False) * 0.30
        + sector_pct(df, "FCF_Yield", ascending=True) * 0.20
    ).round(0).astype(int)

    raw_core = (
        df["Quality"] * 0.35
        + df["Health"] * 0.35
        + df["Valuation"] * 0.20
        + df["Growth"] * 0.10
    ).round(0).astype(int)
    df["Core_Score"] = np.where(df["Core_Eligible"], raw_core, np.minimum(raw_core, 45))

    df["Satellite_Score"] = (
        df["Growth"] * 0.40
        + df["Valuation"] * 0.30
        + df["Quality"] * 0.20
        + df["Health"] * 0.10
    ).round(0).astype(int)

    df["Overall"] = np.maximum(df["Core_Score"], df["Satellite_Score"])

    def assign_role(r):
        if r["Core_Eligible"] and r["Core_Score"] >= 75:
            return "CORE COMPOUNDER"
        if r["Satellite_Score"] >= 75:
            return "SATELLITE / HIGH-BETA"
        if r["Overall"] >= 60:
            return "WATCHLIST"
        return "PASS / AVOID"

    df["Role_Tag"] = df.apply(assign_role, axis=1)
    df["Last_Updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    df = df.sort_values(by="Core_Score", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1
    df["Rank_Delta"] = df.apply(
        lambda r: (prev_ranks[r["Ticker"]] - r["Rank"]) if r["Ticker"] in prev_ranks else 0,
        axis=1,
    )

    df.to_csv("market_rankings.csv", index=False)
    print(f"Saved {len(df)} ranked stocks to market_rankings.csv")

    # Update automated daily shadow portfolios vs SPY
    update_shadow_portfolios(df)


if __name__ == "__main__":
    main()
