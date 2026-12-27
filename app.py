import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from datetime import date

import pandas as pd
import streamlit as st
import yfinance as yf
from google import genai

st.set_page_config(
    page_title="AI Investment Analyst",
    page_icon="📈",
    layout="wide",
)

# --- API KEY SETUP ---
def get_gemini_client():
    api_key = (
        st.secrets.get("Gemini_API_Key")
        or st.secrets.get("GEMINI_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
    )
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


# --- CORE SCORING ENGINE ---
@st.cache_data(ttl=900, show_spinner=False)
def analyze_stock(ticker: str):
    t = yf.Ticker(ticker.upper())
    info = t.info

    if not info or "currentPrice" not in info:
        return None

    price = info.get("currentPrice", 0)
    pe = info.get("trailingPE")
    fwd_pe = info.get("forwardPE")
    rev_growth = info.get("revenueGrowth")
    profit_margin = info.get("profitMargins")
    roe = info.get("returnOnEquity")
    debt_to_equity = info.get("debtToEquity")
    fcf = info.get("freeCashflow")
    mcap = info.get("marketCap")

    quality_score = 50
    if profit_margin is not None:
        quality_score += 25 if profit_margin > 0.15 else (10 if profit_margin > 0.05 else -15)
    if roe is not None:
        quality_score += 25 if roe > 0.15 else (10 if roe > 0.08 else -15)

    growth_score = 50
    if rev_growth is not None:
        growth_score += 35 if rev_growth > 0.12 else (15 if rev_growth > 0.05 else -20)

    health_score = 60
    if debt_to_equity is not None:
        health_score += 25 if debt_to_equity < 60 else (0 if debt_to_equity < 150 else -30)
    if fcf is not None and fcf > 0:
        health_score += 15

    val_score = 50
    if fwd_pe is not None:
        val_score += 30 if fwd_pe < 20 else (10 if fwd_pe < 30 else -20)

    clamp = lambda x: max(0, min(100, round(x)))
    pillars = {
        "quality": clamp(quality_score),
        "growth": clamp(growth_score),
        "health": clamp(health_score),
        "valuation": clamp(val_score),
    }
    overall = round(sum(pillars.values()) / 4)

    verdict = (
        "STRONG BUY / CORE CANDIDATE" if overall >= 75 else
        "ACCUMULATE / WATCHLIST" if overall >= 60 else
        "HOLD / FAIRLY VALUED" if overall >= 45 else
        "AVOID / HIGH RISK"
    )

    return {
        "ticker": ticker.upper(),
        "name": info.get("shortName", ticker.upper()),
        "sector": info.get("sector", "N/A"),
        "price": round(price, 2),
        "overall_score": overall,
        "verdict": verdict,
        "pillars": pillars,
        "metrics": {
            "Trailing P/E": round(pe, 2) if pe else "N/A",
            "Forward P/E": round(fwd_pe, 2) if fwd_pe else "N/A",
            "Revenue Growth %": round(rev_growth * 100, 1) if rev_growth is not None else "N/A",
            "Profit Margin %": round(profit_margin * 100, 1) if profit_margin is not None else "N/A",
            "ROE %": round(roe * 100, 1) if roe is not None else "N/A",
            "Debt to Equity": round(debt_to_equity, 1) if debt_to_equity is not None else "N/A",
            "FCF Yield %": round((fcf / mcap) * 100, 2) if (fcf and mcap) else "N/A",
        },
    }


def fetch_headlines(ticker: str):
    headlines = []
    try:
        raw_news = yf.Ticker(ticker.upper()).news or []
        for item in raw_news[:5]:
            content = item.get("content", item)
            title = content.get("title")
            if title:
                headlines.append(f"- {title}")
    except Exception:
        pass
    return "\n".join(headlines) if headlines else "No recent headlines available."


def stream_committee_memo(client, scorecard: dict):
    news_block = fetch_headlines(scorecard["ticker"])
    prompt = f"""
You are a disciplined, long-term Chief Investment Officer advising a beginner-to-intermediate investor building a Core-and-Satellite portfolio.

Analyze the following live quantitative scorecard and recent news for {scorecard['name']} ({scorecard['ticker']}):

QUANTITATIVE SCORECARD:
{json.dumps(scorecard, indent=2)}

RECENT NEWS HEADLINES:
{news_block}

Write a clear, plain-English Investment Committee Memo with these exact sections:
1. **Bottom-Line Verdict** (2 sentences max: Is this a Core holding, a Satellite stock, or a Pass right now, and why?)
2. **The Bull Case** (3 specific reasons this business could compound wealth over 5+ years, referencing the actual metrics above)
3. **The Bear Case & Red Flags** (3 specific risks—valuation, debt, margin pressure, or headline risks)
4. **Portfolio Fit & Next Step** (What a beginner should watch for in the next earnings report before committing real money)

Keep it sharp, objective, and free of hype.
"""
    for model_name in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
        try:
            stream = client.models.generate_content_stream(
                model=model_name,
                contents=prompt,
            )
            for chunk in stream:
                if chunk.text:
                    yield chunk.text
            return
        except Exception:
            continue
    yield "Could not generate memo right now. Wait 30 seconds and try again."


# --- PAPER PORTFOLIO STATE ---
if "portfolio" not in st.session_state:
    st.session_state.portfolio = pd.DataFrame(columns=[
        "Date", "Ticker", "Role", "Dollars_Invested",
        "Entry_Price", "Shares", "SPY_Entry_Price", "Model_Score"
    ])


# --- HEADER ---
st.title("📈 AI Investment Analyst")
st.caption("Live Fundamental Scorecard • Gemini Investment Committee • Paper Portfolio vs. SPY")

client = get_gemini_client()
if not client:
    st.warning("Add `Gemini_API_Key` in Streamlit Cloud Secrets to enable the AI Investment Committee.")

tab1, tab2, tab3 = st.tabs([
    "🔍 Stock Scorecard & AI Memo",
    "📊 Watchlist Screener",
    "💼 Paper Portfolio vs. SPY",
])

# ==========================================
# TAB 1: SINGLE STOCK SCORECARD & AI MEMO
# ==========================================
with tab1:
    col_in, col_btn = st.columns([3, 1])
    with col_in:
        ticker_input = st.text_input("Enter a stock ticker", value="MSFT", max_chars=10).strip().upper()
    with col_btn:
        st.write("")
        st.write("")
        analyze_clicked = st.button("Analyze Stock", type="primary", use_container_width=True)

    if analyze_clicked or ticker_input:
        with st.spinner(f"Fetching live fundamentals for {ticker_input}..."):
            data = analyze_stock(ticker_input)

        if not data:
            st.error(f"Could not find live data for `{ticker_input}`. Check the symbol and try again.")
        else:
            st.subheader(f"{data['name']} ({data['ticker']}) — ${data['price']:,.2f}")
            st.markdown(f"**Sector:** {data['sector']} &nbsp;|&nbsp; **Verdict:** `{data['verdict']}`")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Overall Score", f"{data['overall_score']}/100")
            m2.metric("Quality", f"{data['pillars']['quality']}/100")
            m3.metric("Growth", f"{data['pillars']['growth']}/100")
            m4.metric("Health", f"{data['pillars']['health']}/100")
            m5.metric("Valuation", f"{data['pillars']['valuation']}/100")

            st.divider()
            left, right = st.columns([1, 2])

            with left:
                st.markdown("#### Key Fundamentals")
                metrics_df = pd.DataFrame(
                    list(data["metrics"].items()),
                    columns=["Metric", "Value"],
                )
                st.dataframe(metrics_df, hide_index=True, use_container_width=True)

            with right:
                st.markdown("#### AI Investment Committee Memo")
                if st.button(f"Generate AI Memo for {data['ticker']}", use_container_width=True):
                    if not client:
                        st.error("Missing Gemini API key in Secrets.")
                    else:
                        st.write_stream(stream_committee_memo(client, data))

# ==========================================
# TAB 2: WATCHLIST SCREENER
# ==========================================
with tab2:
    st.markdown("Scan and rank multiple stocks side-by-side (10-second timeout per ticker).")
    watchlist_text = st.text_input(
        "Watchlist (comma-separated tickers)",
        value="MSFT, AAPL, NVDA, COST, JNJ",
    )

    if st.button("Run Watchlist Screener", type="primary"):
        tickers = [t.strip().upper() for t in watchlist_text.split(",") if t.strip()]
        rows = []
        progress = st.progress(0, text="Starting scan...")

        for idx, sym in enumerate(tickers):
            progress.progress((idx + 1) / len(tickers), text=f"Checking {sym}...")
            try:
                with ThreadPoolExecutor(max_workers=1) as ex:
                    res = ex.submit(analyze_stock, sym).result(timeout=10)
                if res:
                    rows.append({
                        "Ticker": res["ticker"],
                        "Price": res["price"],
                        "Overall": res["overall_score"],
                        "Quality": res["pillars"]["quality"],
                        "Growth": res["pillars"]["growth"],
                        "Health": res["pillars"]["health"],
                        "Valuation": res["pillars"]["valuation"],
                        "Fwd P/E": res["metrics"]["Forward P/E"],
                        "Rev Growth %": res["metrics"]["Revenue Growth %"],
                        "Verdict": res["verdict"],
                    })
                time.sleep(0.4)
            except TimeoutError:
                st.toast(f"{sym} timed out (skipped)")
            except Exception:
                continue

        progress.empty()
        if rows:
            df = pd.DataFrame(rows).sort_values(by="Overall", ascending=False).reset_index(drop=True)
            st.dataframe(df, hide_index=True, use_container_width=True)
        else:
            st.warning("No stocks returned data. Yahoo Finance may be temporarily rate-limiting—try again in 1 minute.")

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

    # Save / Load CSV so your portfolio persists across browser sessions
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

    # Live Benchmark Table
    df_port = st.session_state.portfolio
    if df_port.empty:
        st.info("No paper trades logged yet. Add a trade above or upload your CSV from Google Drive.")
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
