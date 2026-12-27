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
    page_title="AI Investment Analyst v2",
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


@st.cache_data(ttl=900, show_spinner=False)
def get_4yr_deep_dive(ticker: str):
    t = yf.Ticker(ticker.upper())
    info = t.info or {}
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if not price:
        return None

    # Build 4-year financial summary table
    inc = t.income_stmt
    cf = t.cashflow
    bs = t.balance_sheet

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
        r = rev.get(y, np.nan)
        n = net.get(y, np.nan)
        f = fcf.get(y, np.nan)
        d = debt.get(y, np.nan)
        s = shares.get(y, np.nan)
        history_rows.append({
            "Year": str(y)[:4],
            "Revenue ($B)": round(r / 1e9, 2) if pd.notna(r) else None,
            "Net Income ($B)": round(n / 1e9, 2) if pd.notna(n) else None,
            "Profit Margin %": round((n / r) * 100, 1) if (pd.notna(r) and pd.notna(n) and r != 0) else None,
            "Free Cash Flow ($B)": round(f / 1e9, 2) if pd.notna(f) else None,
            "Total Debt ($B)": round(d / 1e9, 2) if pd.notna(d) else None,
            "Diluted Shares (M)": round(s / 1e6, 1) if pd.notna(s) else None,
        })

    # 1-Year Price Chart vs SPY
    chart_df = pd.DataFrame()
    try:
        h_stock = t.history(period="1y")["Close"]
        h_spy = yf.Ticker("SPY").history(period="1y")["Close"]
        if not h_stock.empty and not h_spy.empty:
            comb = pd.DataFrame({
                ticker.upper(): (h_stock / h_stock.iloc[0] - 1) * 100,
                "SPY (S&P 500)": (h_spy / h_spy.iloc[0] - 1) * 100,
            }).dropna()
            chart_df = comb
    except Exception:
        pass

    return {
        "ticker": ticker.upper(),
        "name": info.get("shortName", ticker.upper()),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "price": round(float(price), 2),
        "market_cap_B": round(info["marketCap"] / 1e9, 1) if info.get("marketCap") else "N/A",
        "forward_PE": round(info["forwardPE"], 2) if info.get("forwardPE") else "N/A",
        "trailing_PE": round(info["trailingPE"], 2) if info.get("trailingPE") else "N/A",
        "roe_pct": round(info["returnOnEquity"] * 100, 1) if info.get("returnOnEquity") is not None else "N/A",
        "debt_to_equity": round(info["debtToEquity"], 1) if info.get("debtToEquity") is not None else "N/A",
        "history_4yr": history_rows,
        "chart_df": chart_df,
    }


def fetch_headlines(ticker: str):
    def _get():
        raw = yf.Ticker(ticker.upper()).news or []
        out = []
        for item in raw[:5]:
            c = item.get("content", item)
            if c.get("title"):
                out.append(f"- {c['title']}")
        return out

    ex = ThreadPoolExecutor(max_workers=1)
    future = ex.submit(_get)
    try:
        items = future.result(timeout=4)
        return "\n".join(items) if items else "No recent headlines available."
    except Exception:
        return "No recent headlines available."
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def stream_deep_memo(client, deep_data: dict, sector_row: dict | None):
    news_block = fetch_headlines(deep_data["ticker"])
    payload = {k: v for k, v in deep_data.items() if k != "chart_df"}
    if sector_row:
        payload["sector_relative_scores"] = {
            "Overall": sector_row.get("Overall"),
            "Quality": sector_row.get("Quality"),
            "Growth": sector_row.get("Growth"),
            "Health": sector_row.get("Health"),
            "Valuation": sector_row.get("Valuation"),
            "Verdict": sector_row.get("Verdict"),
        }

    prompt = f"""
You are a disciplined, long-term Chief Investment Officer advising an investor building a Core-and-Satellite portfolio.

Analyze the following 4-YEAR FINANCIAL TRAJECTORY, sector-relative scores, and recent news for {deep_data['name']} ({deep_data['ticker']}):

4-YEAR FUNDAMENTALS & SCORES:
{json.dumps(payload, indent=2, default=str)}

RECENT NEWS HEADLINES:
{news_block}

Write a thorough, plain-English Investment Committee Memo with these exact sections:
1. **Bottom-Line Verdict** (Core holding, Satellite stock, or Pass right now—and why)
2. **4-Year Trajectory Analysis** (Is revenue accelerating or slowing? Are margins expanding? Is Free Cash Flow consistently backing up Net Income? Are they buying back shares or diluting investors?)
3. **The Bull Case** (3 specific compounding drivers grounded in the multi-year numbers)
4. **The Bear Case & Red Flags** (3 concrete risks—valuation, debt trend, FCF compression, or cyclicality)
5. **Portfolio Fit & Next Earnings Catalyst** (Exact metric to watch next quarter before committing capital)

Keep it sharp, objective, and free of hype.
"""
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

st.title("📈 AI Investment Analyst v2")
st.caption("Mass-Scale S&P 500 Sector-Relative Screener • 4-Year Financial Deep Dive • Paper Portfolio vs. SPY")

client = get_gemini_client()
rankings_df = load_market_rankings()

tab1, tab2, tab3 = st.tabs([
    "🌐 S&P 500 Mass Screener",
    "🔬 4-Year Deep Dive & AI Memo",
    "💼 Paper Portfolio vs. SPY",
])

# ==========================================
# TAB 1: MASS-SCALE S&P 500 SCREENER
# ==========================================
with tab1:
    if rankings_df.empty:
        st.info(
            "Waiting for your first S&P 500 scan to finish! "
            "Go to **GitHub → Actions → Daily S&P 500 Deep Scan → Run workflow**. "
            "Once it finishes (~6–8 min), refresh this page to see all 500 ranked stocks instantly."
        )
    else:
        last_up = rankings_df["Last_Updated"].iloc[0] if "Last_Updated" in rankings_df.columns else "Recently"
        st.caption(f"Loaded **{len(rankings_df)} S&P 500 stocks** instantaneously • Last updated: `{last_up}`")

        f1, f2, f3 = st.columns(3)
        sectors = ["All Sectors"] + sorted(rankings_df["Sector"].dropna().unique().tolist())
        sel_sector = f1.selectbox("Filter by Sector", sectors)
        min_score = f2.slider("Minimum Overall Score", 0, 100, 70)
        verdict_filter = f3.multiselect(
            "Verdict",
            ["STRONG BUY / CORE", "ACCUMULATE / WATCHLIST", "HOLD / FAIRLY VALUED", "AVOID / HIGH RISK"],
            default=["STRONG BUY / CORE", "ACCUMULATE / WATCHLIST"],
        )

        filtered = rankings_df[rankings_df["Overall"] >= min_score]
        if sel_sector != "All Sectors":
            filtered = filtered[filtered["Sector"] == sel_sector]
        if verdict_filter:
            filtered = filtered[filtered["Verdict"].isin(verdict_filter)]

        display_cols = [
            "Ticker", "Name", "Sector", "Price", "Overall", "Quality", "Growth",
            "Health", "Valuation", "Rev_CAGR_3Y", "Profit_Margin", "FCF_Yield",
            "Fwd_PE", "Return_1Y", "Verdict"
        ]
        st.dataframe(filtered[display_cols], hide_index=True, use_container_width=True, height=520)

# ==========================================
# TAB 2: 4-YEAR DEEP DIVE & AI MEMO
# ==========================================
with tab2:
    c_in, c_btn = st.columns([3, 1])
    with c_in:
        ticker_input = st.text_input("Enter any stock ticker for 4-Year Deep Dive", value="MSFT").strip().upper()
    with c_btn:
        st.write("")
        st.write("")
        run_btn = st.button("Load 4-Year Analysis", type="primary", use_container_width=True)

    if run_btn or ticker_input:
        with st.spinner(f"Pulling 4-year financial statements & price history for {ticker_input}..."):
            deep = get_4yr_deep_dive(ticker_input)

        if not deep:
            st.error(f"Could not find data for `{ticker_input}`.")
        else:
            st.subheader(f"{deep['name']} ({deep['ticker']}) — ${deep['price']:,.2f}")
            st.markdown(
                f"**Sector:** {deep['sector']} ({deep['industry']}) &nbsp;|&nbsp; "
                f"**Market Cap:** ${deep['market_cap_B']}B &nbsp;|&nbsp; "
                f"**Fwd P/E:** {deep['forward_PE']} &nbsp;|&nbsp; "
                f"**ROE:** {deep['roe_pct']}%"
            )

            # Show sector-relative scores if ticker is in S&P 500 rankings
            sector_row = None
            if not rankings_df.empty and ticker_input in rankings_df["Ticker"].values:
                sector_row = rankings_df[rankings_df["Ticker"] == ticker_input].iloc[0].to_dict()
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Sector-Adjusted Score", f"{sector_row['Overall']}/100")
                m2.metric("Quality (vs Peers)", f"{sector_row['Quality']}/100")
                m3.metric("Growth (vs Peers)", f"{sector_row['Growth']}/100")
                m4.metric("Health (vs Peers)", f"{sector_row['Health']}/100")
                m5.metric("Valuation (vs Peers)", f"{sector_row['Valuation']}/100")

            st.divider()
            left, right = st.columns([1.2, 1])

            with left:
                st.markdown("#### 4-Year Financial Trajectory")
                st.dataframe(pd.DataFrame(deep["history_4yr"]), hide_index=True, use_container_width=True)

            with right:
                st.markdown("#### 1-Year Return (%) vs. S&P 500")
                if not deep["chart_df"].empty:
                    st.line_chart(deep["chart_df"], height=240)
                else:
                    st.caption("Price chart unavailable.")

            st.divider()
            st.markdown("#### AI Investment Committee Memo (4-Year Context)")
            if st.button(f"Generate Deep-Dive Memo for {deep['ticker']}", type="primary"):
                if not client:
                    st.error("Missing Gemini_API_Key in Streamlit Secrets.")
                else:
                    with st.spinner("Analyzing 4-year statements and recent news..."):
                        st.write_stream(stream_deep_memo(client, deep, sector_row))

# ==========================================
# TAB 3: PAPER PORTFOLIO VS. SPY
# ==========================================
with tab3:
    st.markdown("Log virtual trades and track your real-time **Alpha vs. S&P 500 (SPY)**.")

    with st.expander("➕ Log a New Paper Buy", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        buy_ticker = c1.text_input("Ticker", value="VOO").strip().upper()
        buy_dollars = c2.number_input("Dollars ($)", min_value=50.0, value=1000.0, step=100.0)
        buy_role = c3.selectbox("Role", ["Core", "Satellite"])
        buy_score = c4.number_input("Model Score (optional)", min_value=0, max_value=100, value=0)

        if st.button("Paper Buy", type="primary"):
            try:
                stock_price = yf.Ticker(buy_ticker).fast_info["lastPrice"]
                spy_price = yf.Ticker("SPY").fast_info["lastPrice"]
                shares = buy_dollars / stock_price

                new_row = pd.DataFrame([{
                    "Date": str(date.today()),
                    "Ticker": buy_ticker,
                    "Role": buy_role,
                    "Dollars_Invested": round(buy_dollars, 2),
                    "Entry_Price": round(stock_price, 2),
                    "Shares": round(shares, 4),
                    "SPY_Entry_Price": round(spy_price, 2),
                    "Model_Score": buy_score if buy_score > 0 else "N/A",
                }])
                st.session_state.portfolio = pd.concat(
                    [st.session_state.portfolio, new_row], ignore_index=True
                )
                st.success(f"Logged ${buy_dollars:,.2f} of {buy_ticker} @ ${stock_price:.2f}")
            except Exception as e:
                st.error(f"Could not fetch live price for {buy_ticker}: {e}")

    u1, u2 = st.columns(2)
    with u1:
        uploaded = st.file_uploader("Upload saved portfolio CSV", type="csv")
        if uploaded is not None:
            st.session_state.portfolio = pd.read_csv(uploaded)
    with u2:
        if not st.session_state.portfolio.empty:
            st.download_button(
                "💾 Download Portfolio CSV",
                data=st.session_state.portfolio.to_csv(index=False),
                file_name="ai_analyst_portfolio.csv",
                mime="text/csv",
            )

    df_port = st.session_state.portfolio
    if df_port.empty:
        st.info("No paper trades logged yet. Add a trade above or upload your CSV.")
    else:
        spy_now = yf.Ticker("SPY").fast_info["lastPrice"]
        live_rows = []
        for _, row in df_port.iterrows():
            curr_price = yf.Ticker(row["Ticker"]).fast_info["lastPrice"]
            curr_val = row["Shares"] * curr_price
            ret_pct = ((curr_price / row["Entry_Price"]) - 1) * 100
            spy_ret_pct = ((spy_now / row["SPY_Entry_Price"]) - 1) * 100
            live_rows.append({
                "Date": row["Date"],
                "Ticker": row["Ticker"],
                "Role": row["Role"],
                "Invested ($)": row["Dollars_Invested"],
                "Current ($)": round(curr_val, 2),
                "Return %": round(ret_pct, 2),
                "SPY Return %": round(spy_ret_pct, 2),
                "Alpha vs SPY %": round(ret_pct - spy_ret_pct, 2),
                "Model Score": row["Model_Score"],
            })

        report = pd.DataFrame(live_rows)
        total_in = report["Invested ($)"].sum()
        total_now = report["Current ($)"].sum()
        total_ret = ((total_now / total_in) - 1) * 100
        spy_equiv = (df_port["Dollars_Invested"] * (spy_now / df_port["SPY_Entry_Price"])).sum()
        spy_total_ret = ((spy_equiv / total_in) - 1) * 100

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Portfolio Value", f"${total_now:,.2f}", f"${total_now - total_in:+,.2f}")
        k2.metric("Your Return", f"{total_ret:+.2f}%")
        k3.metric("SPY Benchmark", f"{spy_total_ret:+.2f}%")
        k4.metric("Net Alpha", f"{total_ret - spy_total_ret:+.2f}%")

        st.dataframe(report, hide_index=True, use_container_width=True)
