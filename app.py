import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from google import genai

st.set_page_config(
    page_title="AI Investment Analyst v4",
    page_icon="📈",
    layout="wide",
)


def get_gemini_client():
    api_key = (
        st.secrets.get("Gemini_API_Key")
        or st.secrets.get("GEMINI_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
    )
    return genai.Client(api_key=api_key) if api_key else None


@st.cache_data(ttl=600, show_spinner=False)
def load_market_rankings():
    if os.path.exists("market_rankings.csv"):
        return pd.read_csv("market_rankings.csv")
    return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def load_performance_log():
    if os.path.exists("performance_log.csv"):
        return pd.read_csv("performance_log.csv")
    return pd.DataFrame()


def run_with_timeout(fn, timeout_sec=4, default=None):
    ex = ThreadPoolExecutor(max_workers=1)
    future = ex.submit(fn)
    try:
        return future.result(timeout=timeout_sec)
    except Exception:
        return default
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


@st.cache_data(ttl=1800, show_spinner=False)
def load_macro_and_sectors():
    macro = {}
    for label, sym in [("SPY (S&P 500)", "SPY"), ("VIX (Volatility)", "^VIX"), ("10Y Yield (%)", "^TNX")]:
        try:
            h = yf.Ticker(sym).history(period="1mo")["Close"].dropna()
            if len(h) >= 2:
                val = float(h.iloc[-1])
                chg = ((h.iloc[-1] / h.iloc[0]) - 1) * 100
                macro[label] = (round(val, 2), round(chg, 2))
        except Exception:
            pass

    sector_etfs = {
        "Technology": "XLK", "Financials": "XLF", "Healthcare": "XLV",
        "Consumer Discretionary": "XLY", "Communication": "XLC", "Industrials": "XLI",
        "Consumer Staples": "XLP", "Energy": "XLE", "Utilities": "XLU",
        "Real Estate": "XLRE", "Materials": "XLB",
    }
    rows = []
    for name, etf in sector_etfs.items():
        try:
            h = yf.Ticker(etf).history(period="3mo")["Close"].dropna()
            if len(h) > 25:
                r1m = ((h.iloc[-1] / h.iloc[-21]) - 1) * 100
                r3m = ((h.iloc[-1] / h.iloc[0]) - 1) * 100
                rows.append({"Sector": name, "ETF": etf, "1M Return %": round(r1m, 1), "3M Return %": round(r3m, 1)})
        except Exception:
            continue
    sec_df = pd.DataFrame(rows).sort_values("1M Return %", ascending=False) if rows else pd.DataFrame()
    return macro, sec_df


@st.cache_data(ttl=900, show_spinner=False)
def get_4yr_deep_dive(ticker: str):
    t = yf.Ticker(ticker.upper())
    info = t.info or {}
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if not price:
        return None
    price = float(price)

    inc, cf, bs = t.income_stmt, t.cashflow, t.balance_sheet

    def grab(df, names):
        if df is None or df.empty:
            return pd.Series(dtype=float)
        for n in names:
            if n in df.index:
                return df.loc[n].dropna()
        return pd.Series(dtype=float)

    rev = grab(inc, ["Total Revenue", "Operating Revenue"])
    net = grab(inc, ["Net Income", "Net Income Common Stockholders"])
    fcf = grab(cf, ["Free Cash Flow"])
    debt = grab(bs, ["Total Debt"])
    shares = grab(inc, ["Diluted Average Shares", "Basic Average Shares"])

    years = sorted(set(rev.index) | set(net.index) | set(fcf.index))[-4:]
    history_rows = []
    for y in years:
        r, n, f, d, s = rev.get(y, np.nan), net.get(y, np.nan), fcf.get(y, np.nan), debt.get(y, np.nan), shares.get(y, np.nan)
        history_rows.append({
            "Year": str(y)[:4],
            "Revenue ($B)": round(r / 1e9, 2) if pd.notna(r) else None,
            "Net Income ($B)": round(n / 1e9, 2) if pd.notna(n) else None,
            "Profit Margin %": round((n / r) * 100, 1) if (pd.notna(r) and pd.notna(n) and r != 0) else None,
            "Free Cash Flow ($B)": round(f / 1e9, 2) if pd.notna(f) else None,
            "Total Debt ($B)": round(d / 1e9, 2) if pd.notna(d) else None,
            "Diluted Shares (M)": round(s / 1e6, 1) if pd.notna(s) else None,
        })

    chart_df = pd.DataFrame()
    try:
        h_stock = t.history(period="1y")["Close"]
        h_spy = yf.Ticker("SPY").history(period="1y")["Close"]
        if not h_stock.empty and not h_spy.empty:
            chart_df = pd.DataFrame({
                ticker.upper(): (h_stock / h_stock.iloc[0] - 1) * 100,
                "SPY (S&P 500)": (h_spy / h_spy.iloc[0] - 1) * 100,
            }).dropna()
    except Exception:
        pass

    target_price = info.get("targetMeanPrice")
    target_upside = round(((target_price / price) - 1) * 100, 1) if target_price else "N/A"
    analyst_rec = str(info.get("recommendationKey", "N/A")).upper()
    analyst_count = info.get("numberOfAnalystOpinions", "N/A")

    def _get_earnings_streak():
        eh = t.earnings_history
        if eh is None or eh.empty:
            return "Unavailable"
        recent = eh.tail(4)
        beats = int((recent["epsActual"] > recent["epsEstimate"]).sum())
        return f"Beat {beats} of last {len(recent)} quarters"

    def _get_insider_signal():
        ins = t.insider_transactions
        if ins is None or ins.empty:
            return "No recent insider data"
        recent = ins.head(15)
        col = "Text" if "Text" in recent.columns else ("Transaction" if "Transaction" in recent.columns else None)
        if not col:
            return "No recent insider data"
        buys = int(recent[col].astype(str).str.contains("Purchase|Buy", case=False, na=False).sum())
        sells = int(recent[col].astype(str).str.contains("Sale|Sell", case=False, na=False).sum())
        if buys > sells:
            return f"Net Buying ({buys} buys vs {sells} sells)"
        elif sells > buys:
            return f"Net Selling ({buys} buys vs {sells} sells)"
        return f"Neutral ({buys} buys vs {sells} sells)"

    return {
        "ticker": ticker.upper(),
        "name": info.get("shortName", ticker.upper()),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "price": round(price, 2),
        "market_cap_B": round(info["marketCap"] / 1e9, 1) if info.get("marketCap") else "N/A",
        "forward_PE": round(info["forwardPE"], 2) if info.get("forwardPE") else "N/A",
        "analyst_target": round(target_price, 2) if target_price else "N/A",
        "analyst_upside_pct": target_upside,
        "analyst_rating": f"{analyst_rec} ({analyst_count} analysts)",
        "earnings_streak": run_with_timeout(_get_earnings_streak, 4, "Unavailable"),
        "insider_signal": run_with_timeout(_get_insider_signal, 4, "Unavailable"),
        "history_4yr": history_rows,
        "chart_df": chart_df,
    }


def fetch_headlines(ticker: str):
    def _get():
        raw = yf.Ticker(ticker.upper()).news or []
        return [f"- {item.get('content', item)['title']}" for item in raw[:5] if item.get("content", item).get("title")]
    items = run_with_timeout(_get, 4, [])
    return "\n".join(items) if items else "No recent headlines available."


def stream_gemini(client, prompt: str):
    for model_name in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
        try:
            stream = client.models.generate_content_stream(model=model_name, contents=prompt)
            for chunk in stream:
                if chunk.text:
                    yield chunk.text
            return
        except Exception:
            continue
    yield "Could not generate memo right now. Wait 30 seconds and try again."


# --- PORTFOLIO STATE ---
if "portfolio" not in st.session_state:
    st.session_state.portfolio = pd.DataFrame(columns=[
        "Date", "Ticker", "Role", "Dollars_Invested",
        "Entry_Price", "Shares", "SPY_Entry_Price", "Model_Score"
    ])

st.title("📈 AI Investment Analyst v4")
st.caption("Core vs. Satellite • DCF Intrinsic Value • Accounting Red Flags • Macro Rotation • Auto-Tracked Benchmark")

client = get_gemini_client()
rankings_df = load_market_rankings()
perf_df = load_performance_log()
is_v4_data = not rankings_df.empty and "Core_Score" in rankings_df.columns

tab1, tab2, tab3, tab4 = st.tabs([
    "🌐 S&P 500 Screener & Macro",
    "🔬 4-Year Deep Dive & Signals",
    "⚔️ Head-to-Head Battle",
    "📊 Auto Benchmark & Sizer",
])

# ==========================================
# TAB 1: SCREENER, DAILY MOVERS & MACRO
# ==========================================
with tab1:
    with st.expander("🌍 Live Macro & Sector Money-Flow Radar", expanded=False):
        with st.spinner("Loading live macro & sector ETFs..."):
            macro_data, sec_df = load_macro_and_sectors()
        if macro_data:
            mc = st.columns(len(macro_data))
            for idx, (k, (val, chg)) in enumerate(macro_data.items()):
                mc[idx].metric(k, f"{val:,.2f}", f"{chg:+.2f}% (1M)")
        if not sec_df.empty:
            st.dataframe(sec_df, hide_index=True, use_container_width=True)

    if not is_v4_data:
        st.info(
            "Ready for your first **v4** S&P 500 scan! "
            "Go to **GitHub → Actions → Daily S&P 500 Deep Scan → Run workflow**. "
            "Once it turns green (~7 min), press `C` then `R` here."
        )
    else:
        last_up = rankings_df["Last_Updated"].iloc[0] if "Last_Updated" in rankings_df.columns else "Recently"
        st.caption(f"Loaded **{len(rankings_df)} S&P 500 stocks** • Last updated: `{last_up}`")

        mode = st.radio(
            "Strategy Lens",
            ["🛡️ Core Compounders (Anti-Trap)", "🚀 Satellite / High-Upside", "🔥 Triple-Green Setups"],
            horizontal=True,
        )
        score_col = "Satellite_Score" if "Satellite" in mode else "Core_Score"

        f1, f2, f3, f4 = st.columns(4)
        sectors = ["All Sectors"] + sorted(rankings_df["Sector"].dropna().unique().tolist())
        sel_sector = f1.selectbox("Sector", sectors)
        min_score = f2.slider(f"Min {score_col.replace('_', ' ')}", 0, 100, 70)
        regimes = sorted(rankings_df["Tech_Regime"].dropna().unique().tolist())
        sel_regimes = f3.multiselect("Technical Regime", regimes, default=regimes)
        min_mos = f4.slider("Min Margin of Safety (%)", -100, 80, -100)

        filtered = rankings_df.copy()
        if "Triple-Green" in mode:
            filtered = filtered[
                (filtered["Core_Eligible"] == True)
                & (filtered["Core_Score"] >= 75)
                & (filtered["Margin_of_Safety"].fillna(-999) >= 10)
                & (filtered["Tech_Regime"].isin(["Healthy Uptrend", "Oversold Dip"]))
            ]
        else:
            filtered = filtered[filtered[score_col] >= min_score]
            if "Core" in mode:
                filtered = filtered[filtered["Core_Eligible"] == True]
            if sel_sector != "All Sectors":
                filtered = filtered[filtered["Sector"] == sel_sector]
            if sel_regimes:
                filtered = filtered[filtered["Tech_Regime"].isin(sel_regimes)]
            if min_mos > -100:
                filtered = filtered[filtered["Margin_of_Safety"].fillna(-999) >= min_mos]

        filtered = filtered.sort_values(by=score_col, ascending=False)

        display_cols = [
            c for c in [
                "Ticker", "Name", "Sector", "Price", "Fair_Value", "Margin_of_Safety",
                "Core_Score", "Satellite_Score", "Rank_Delta", "ROIC",
                "Cash_Conversion", "Max_Drawdown_1Y", "Tech_Regime", "Role_Tag"
            ] if c in filtered.columns
        ]
        st.dataframe(filtered[display_cols], hide_index=True, use_container_width=True, height=520)

# ==========================================
# TAB 2: 4-YEAR DEEP DIVE & SIGNALS
# ==========================================
with tab2:
    c_in, c_btn = st.columns([3, 1])
    with c_in:
        ticker_input = st.text_input("Enter any stock ticker for v4 Deep Dive", value="MSFT").strip().upper()
    with c_btn:
        st.write("")
        st.write("")
        run_btn = st.button("Load v4 Analysis", type="primary", use_container_width=True)

    if run_btn or ticker_input:
        with st.spinner(f"Pulling 4-year statements, DCF, accounting & insider signals for {ticker_input}..."):
            deep = get_4yr_deep_dive(ticker_input)

        if not deep:
            st.error(f"Could not find data for `{ticker_input}`.")
        else:
            st.subheader(f"{deep['name']} ({deep['ticker']}) — ${deep['price']:,.2f}")
            st.markdown(
                f"**Sector:** {deep['sector']} ({deep['industry']}) &nbsp;|&nbsp; "
                f"**Market Cap:** ${deep['market_cap_B']}B &nbsp;|&nbsp; "
                f"**Fwd P/E:** {deep['forward_PE']}"
            )

            sector_row = None
            if is_v4_data and ticker_input in rankings_df["Ticker"].values:
                sector_row = rankings_df[rankings_df["Ticker"] == ticker_input].iloc[0].to_dict()
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Role Tag", sector_row["Role_Tag"])
                m2.metric("Core Score", f"{sector_row['Core_Score']}/100")
                m3.metric("Satellite Score", f"{sector_row['Satellite_Score']}/100")
                fv = f"${sector_row['Fair_Value']:,.2f}" if pd.notna(sector_row.get("Fair_Value")) else "N/A"
                mos = f"{sector_row['Margin_of_Safety']:+.1f}% MoS" if pd.notna(sector_row.get("Margin_of_Safety")) else None
                m4.metric("DCF Fair Value", fv, mos)
                m5.metric("Technical Regime", sector_row["Tech_Regime"])

            s1, s2, s3 = st.columns(3)
            s1.info(f"**Earnings Streak:** {deep['earnings_streak']}")
            s2.info(f"**Wall Street Target:** ${deep['analyst_target']} ({deep['analyst_upside_pct']}%) • {deep['analyst_rating']}")
            s3.info(f"**Insider Activity:** {deep['insider_signal']}")

            st.divider()
            left, right = st.columns([1.2, 1])
            with left:
                st.markdown("#### 4-Year Financial Trajectory")
                st.dataframe(pd.DataFrame(deep["history_4yr"]), hide_index=True, use_container_width=True)
            with right:
                st.markdown("#### 1-Year Return (%) vs. S&P 500")
                if not deep["chart_df"].empty:
                    st.line_chart(deep["chart_df"], height=240)

            st.divider()
            if st.button(f"Generate v4 CIO Memo for {deep['ticker']}", type="primary"):
                if not client:
                    st.error("Missing Gemini_API_Key in Streamlit Secrets.")
                else:
                    news_block = fetch_headlines(deep["ticker"])
                    payload = {k: v for k, v in deep.items() if k != "chart_df"}
                    if sector_row:
                        payload["v4_quant_model"] = sector_row
                    prompt = f"""
You are a disciplined, long-term Chief Investment Officer. Analyze this full v4 dossier for {deep['name']} ({deep['ticker']}):
{json.dumps(payload, indent=2, default=str)}

RECENT NEWS:
{news_block}

Write a sharp Investment Committee Memo with:
1. **Bottom-Line Verdict** (Core Compounder, Satellite, or Pass—explicitly judge the quant Role_Tag & Margin of Safety)
2. **4-Year Trajectory & Accounting Quality** (Revenue, Margins, FCF, ROIC, Cash Conversion, Interest Coverage)
3. **Signals Check** (Earnings streak, Wall Street target, Insiders, Technical Regime)
4. **Bull Case** (3 concrete drivers)
5. **Bear Case & Red Flags** (3 specific risks)
6. **Action Plan** (Exact catalyst or price level to watch)
"""
                    with st.spinner("Generating v4 CIO Memo..."):
                        st.write_stream(stream_gemini(client, prompt))

# ==========================================
# TAB 3: HEAD-TO-HEAD BATTLE MODE
# ==========================================
with tab3:
    st.markdown("Pit any two stocks against each other—force the CIO to pick **one winner**.")
    b1, b2, b3 = st.columns([2, 2, 1])
    t_a = b1.text_input("Ticker A", value="MSFT").strip().upper()
    t_b = b2.text_input("Ticker B", value="GOOGL").strip().upper()
    b3.write("")
    b3.write("")
    battle_btn = b3.button("⚔️ Battle", type="primary", use_container_width=True)

    if battle_btn and t_a and t_b:
        with st.spinner(f"Loading head-to-head data for {t_a} vs {t_b}..."):
            d_a = get_4yr_deep_dive(t_a)
            d_b = get_4yr_deep_dive(t_b)
        if not d_a or not d_b:
            st.error("Could not load data for one or both tickers.")
        else:
            r_a = rankings_df[rankings_df["Ticker"] == t_a].iloc[0].to_dict() if (is_v4_data and t_a in rankings_df["Ticker"].values) else {}
            r_b = rankings_df[rankings_df["Ticker"] == t_b].iloc[0].to_dict() if (is_v4_data and t_b in rankings_df["Ticker"].values) else {}

            comp = pd.DataFrame([
                {"Metric": "Price ($)", t_a: d_a["price"], t_b: d_b["price"]},
                {"Metric": "DCF Fair Value ($)", t_a: r_a.get("Fair_Value", "N/A"), t_b: r_b.get("Fair_Value", "N/A")},
                {"Metric": "Margin of Safety (%)", t_a: r_a.get("Margin_of_Safety", "N/A"), t_b: r_b.get("Margin_of_Safety", "N/A")},
                {"Metric": "Core Score", t_a: r_a.get("Core_Score", "N/A"), t_b: r_b.get("Core_Score", "N/A")},
                {"Metric": "Satellite Score", t_a: r_a.get("Satellite_Score", "N/A"), t_b: r_b.get("Satellite_Score", "N/A")},
                {"Metric": "ROIC (%)", t_a: r_a.get("ROIC", "N/A"), t_b: r_b.get("ROIC", "N/A")},
                {"Metric": "3Y Rev CAGR (%)", t_a: r_a.get("Rev_CAGR_3Y", "N/A"), t_b: r_b.get("Rev_CAGR_3Y", "N/A")},
                {"Metric": "Technical Regime", t_a: r_a.get("Tech_Regime", "N/A"), t_b: r_b.get("Tech_Regime", "N/A")},
                {"Metric": "Earnings Streak", t_a: d_a["earnings_streak"], t_b: d_b["earnings_streak"]},
                {"Metric": "Insider Activity", t_a: d_a["insider_signal"], t_b: d_b["insider_signal"]},
            ])
            st.dataframe(comp, hide_index=True, use_container_width=True)

            if client:
                prompt = f"""
You are a Chief Investment Officer. Compare {t_a} vs {t_b} using this exact data and PICK ONE WINNER for new capital today.
{t_a}: {json.dumps({k: v for k, v in d_a.items() if k != 'chart_df'}, default=str)} | Quant: {json.dumps(r_a, default=str)}
{t_b}: {json.dumps({k: v for k, v in d_b.items() if k != 'chart_df'}, default=str)} | Quant: {json.dumps(r_b, default=str)}

Format:
1. **The Winner** (Name one winner clearly in sentence 1—no fence-sitting)
2. **Where the Winner Dominates** (3 specific metric advantages)
3. **What Could Flip the Verdict** (The single biggest risk to the winner)
"""
                with st.spinner("CIO deciding the winner..."):
                    st.write_stream(stream_gemini(client, prompt))

# ==========================================
# TAB 4: AUTO BENCHMARK, SIZER & PORTFOLIO
# ==========================================
with tab4:
    st.markdown("#### 📊 Automated Daily Benchmark: Model vs. S&P 500 (SPY)")
    st.caption("Hands-free $10,000 shadow portfolios updated every weekday after close • Auto-rebalanced monthly.")

    if perf_df.empty:
        st.info(
            "Waiting for Day 1 of your automated benchmark! "
            "Run **GitHub → Actions → Daily S&P 500 Deep Scan → Run workflow** once to lock in your starting Top 5 Core and Top 10 Overall portfolios."
        )
    else:
        latest = perf_df.iloc[-1]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Top 5 Core Return",
            f"{latest['Top5_Core_Ret_Pct']:+.2f}%",
            f"{latest['Core5_Alpha_Pct']:+.2f}% vs SPY",
        )
        k2.metric(
            "Top 10 Overall Return",
            f"{latest['Top10_Overall_Ret_Pct']:+.2f}%",
            f"{latest['Overall10_Alpha_Pct']:+.2f}% vs SPY",
        )
        k3.metric("SPY Benchmark", f"{latest['SPY_Ret_Pct']:+.2f}%", f"${latest['SPY_Val']:,.2f}")
        k4.metric("Trading Days Logged", f"{len(perf_df)}", f"Since {perf_df['Date'].iloc[0]}")

        chart_data = perf_df.set_index("Date")[
            ["Top5_Core_Ret_Pct", "Top10_Overall_Ret_Pct", "SPY_Ret_Pct"]
        ].rename(columns={
            "Top5_Core_Ret_Pct": "Top 5 Core (%)",
            "Top10_Overall_Ret_Pct": "Top 10 Overall (%)",
            "SPY_Ret_Pct": "SPY Benchmark (%)",
        })
        st.line_chart(chart_data, height=300)

        h1, h2 = st.columns(2)
        h1.info(f"**Active Top 5 Core Holdings:** {latest['Top5_Core_Tickers']}")
        h2.info(f"**Active Top 10 Overall Holdings:** {latest['Top10_Overall_Tickers']}")

        with st.expander("View Full Daily Performance Log & Download CSV"):
            st.dataframe(perf_df.sort_values("Date", ascending=False), hide_index=True, use_container_width=True)
            st.download_button(
                "💾 Download performance_log.csv",
                data=perf_df.to_csv(index=False),
                file_name="performance_log.csv",
                mime="text/csv",
            )

    st.divider()
    st.markdown("#### ⚖️ Inverse-Volatility Position Sizer")
    st.caption("Automatically allocates less money to wild, volatile stocks and more to steady compounders.")
    s_col1, s_col2 = st.columns([3, 1])
    size_tickers = s_col1.text_input("Tickers to size (comma-separated)", value="MSFT, COST, SNDK")
    total_budget = s_col2.number_input("Total Capital ($)", min_value=500.0, value=10000.0, step=500.0)

    if st.button("Calculate Risk-Balanced Weights"):
        syms = [s.strip().upper() for s in size_tickers.split(",") if s.strip()]
        vols = {}
        for sym in syms:
            if is_v4_data and sym in rankings_df["Ticker"].values:
                v = rankings_df.loc[rankings_df["Ticker"] == sym, "Volatility_1Y"].iloc[0]
                if pd.notna(v) and v > 0:
                    vols[sym] = float(v)
                    continue
            try:
                h = yf.Ticker(sym).history(period="1y")["Close"].dropna()
                vols[sym] = float(h.pct_change().dropna().std() * np.sqrt(252) * 100)
            except Exception:
                pass
        if vols:
            inv = {k: 1.0 / v for k, v in vols.items()}
            tot_inv = sum(inv.values())
            s_rows = [{
                "Ticker": k,
                "1Y Volatility %": round(vols[k], 1),
                "Target Weight %": round((inv[k] / tot_inv) * 100, 1),
                "Suggested Allocation ($)": round(total_budget * (inv[k] / tot_inv), 2),
            } for k in vols]
            st.dataframe(pd.DataFrame(s_rows), hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("#### 💼 Manual Paper Portfolio vs. SPY")
    with st.expander("➕ Log a New Paper Buy"):
        c1, c2, c3, c4 = st.columns(4)
        buy_ticker = c1.text_input("Ticker", value="VOO").strip().upper()
        buy_dollars = c2.number_input("Dollars ($)", min_value=50.0, value=1000.0, step=100.0)
        buy_role = c3.selectbox("Role", ["Core", "Satellite"])
        buy_score = c4.number_input("Model Score (optional)", min_value=0, max_value=100, value=0)
        if st.button("Paper Buy", type="primary"):
            try:
                sp = yf.Ticker(buy_ticker).fast_info["lastPrice"]
                spy_p = yf.Ticker("SPY").fast_info["lastPrice"]
                new_row = pd.DataFrame([{
                    "Date": str(date.today()), "Ticker": buy_ticker, "Role": buy_role,
                    "Dollars_Invested": round(buy_dollars, 2), "Entry_Price": round(sp, 2),
                    "Shares": round(buy_dollars / sp, 4), "SPY_Entry_Price": round(spy_p, 2),
                    "Model_Score": buy_score if buy_score > 0 else "N/A",
                }])
                st.session_state.portfolio = pd.concat([st.session_state.portfolio, new_row], ignore_index=True)
                st.success(f"Logged ${buy_dollars:,.2f} of {buy_ticker} @ ${sp:.2f}")
            except Exception as e:
                st.error(f"Error: {e}")

    u1, u2 = st.columns(2)
    with u1:
        up = st.file_uploader("Upload saved portfolio CSV", type="csv")
        if up is not None:
            st.session_state.portfolio = pd.read_csv(up)
    with u2:
        if not st.session_state.portfolio.empty:
            st.download_button("💾 Download Portfolio CSV", st.session_state.portfolio.to_csv(index=False), "ai_analyst_portfolio.csv", "text/csv")

    df_port = st.session_state.portfolio
    if not df_port.empty:
        spy_now = yf.Ticker("SPY").fast_info["lastPrice"]
        live_rows = []
        for _, row in df_port.iterrows():
            cp = yf.Ticker(row["Ticker"]).fast_info["lastPrice"]
            cv = row["Shares"] * cp
            ret = ((cp / row["Entry_Price"]) - 1) * 100
            sret = ((spy_now / row["SPY_Entry_Price"]) - 1) * 100
            live_rows.append({
                "Date": row["Date"], "Ticker": row["Ticker"], "Role": row["Role"],
                "Invested ($)": row["Dollars_Invested"], "Current ($)": round(cv, 2),
                "Return %": round(ret, 2), "SPY Return %": round(sret, 2),
                "Alpha vs SPY %": round(ret - sret, 2), "Model Score": row["Model_Score"],
            })
        rep = pd.DataFrame(live_rows)
        tin, tnow = rep["Invested ($)"].sum(), rep["Current ($)"].sum()
        tret = ((tnow / tin) - 1) * 100
        sret_tot = (((df_port["Dollars_Invested"] * (spy_now / df_port["SPY_Entry_Price"])).sum() / tin) - 1) * 100
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Portfolio Value", f"${tnow:,.2f}", f"${tnow - tin:+,.2f}")
        k2.metric("Your Return", f"{tret:+.2f}%")
        k3.metric("SPY Benchmark", f"{sret_tot:+.2f}%")
        k4.metric("Net Alpha", f"{tret - sret_tot:+.2f}%")
        st.dataframe(rep, hide_index=True, use_container_width=True)
