import os
import json
import time
import sqlite3
import requests
import textwrap

import streamlit as st
import pandas as pd
import yfinance as yf

from dataclasses import dataclass, field
from dotenv import load_dotenv
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()
OPENAI_API_KEY       = os.getenv("OPENAI_API_KEY", "YOUR_KEY")
ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY", "YOUR_KEY")

MODEL_SMALL  = "gpt-4o-mini"
MODEL_LARGE  = "gpt-4o"

client = OpenAI(api_key=OPENAI_API_KEY)
DB_PATH = "stocks.db"


def get_price_performance(tickers: list, period: str = "1y") -> dict:
    results = {}
    for ticker in tickers:
        try:
            data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if data.empty:
                results[ticker] = {"error": "No data — possibly delisted"}
                continue
            start = float(data["Close"].iloc[0].item())
            end   = float(data["Close"].iloc[-1].item())
            results[ticker] = {
                "start_price": round(start, 2),
                "end_price"  : round(end,   2),
                "pct_change" : round((end - start) / start * 100, 2),
                "period"     : period,
            }
        except Exception as e:
            results[ticker] = {"error": str(e)}
    return results


def get_market_status() -> dict:
    return requests.get(
        f"https://www.alphavantage.co/query?function=MARKET_STATUS"
        f"&apikey={ALPHAVANTAGE_API_KEY}", timeout=10
    ).json()


def get_top_gainers_losers() -> dict:
    return requests.get(
        f"https://www.alphavantage.co/query?function=TOP_GAINERS_LOSERS"
        f"&apikey={ALPHAVANTAGE_API_KEY}", timeout=10
    ).json()


def get_news_sentiment(ticker: str, limit: int = 5) -> dict:
    data = requests.get(
        f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
        f"&tickers={ticker}&limit={limit}&apikey={ALPHAVANTAGE_API_KEY}", timeout=10
    ).json()
    return {
        "ticker": ticker,
        "articles": [
            {
                "title"    : a.get("title"),
                "source"   : a.get("source"),
                "sentiment": a.get("overall_sentiment_label"),
                "score"    : a.get("overall_sentiment_score"),
            }
            for a in data.get("feed", [])[:limit]
        ],
    }


def query_local_db(sql: str) -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql_query(sql, conn)
        conn.close()
        return {"columns": list(df.columns), "rows": df.to_dict(orient="records")}
    except Exception as e:
        return {"error": str(e)}


def get_company_overview(ticker: str) -> dict:
    url = (f"https://www.alphavantage.co/query?function=OVERVIEW"
           f"&symbol={ticker}&apikey={ALPHAVANTAGE_API_KEY}")
    data = requests.get(url, timeout=10).json()
    if "Name" not in data:
        return {"error": f"No overview data for {ticker}"}
    return {
        "ticker"    : ticker,
        "name"      : data.get("Name"),
        "sector"    : data.get("Sector"),
        "pe_ratio"  : data.get("PERatio"),
        "eps"       : data.get("EPS"),
        "market_cap": data.get("MarketCapitalization"),
        "52w_high"  : data.get("52WeekHigh"),
        "52w_low"   : data.get("52WeekLow"),
    }


def get_tickers_by_sector(sector: str) -> dict:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT ticker, company, industry FROM stocks WHERE LOWER(sector) = LOWER(?)",
        conn, params=[sector]
    )
    if df.empty:
        df = pd.read_sql_query(
            "SELECT ticker, company, industry FROM stocks WHERE LOWER(industry) LIKE LOWER(?)",
            conn, params=[f"%{sector}%"]
        )
    conn.close()
    return {"sector": sector, "stocks": df.to_dict(orient="records")}


def _s(name, desc, props, req):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req}}}

SCHEMA_TICKERS  = _s("get_tickers_by_sector",
    "Return all stocks in a sector or industry from the local database.",
    {"sector": {"type": "string"}}, ["sector"])
SCHEMA_PRICE    = _s("get_price_performance",
    "Get % price change for a list of tickers over a time period. Periods: 1mo,3mo,6mo,ytd,1y.",
    {"tickers": {"type": "array", "items": {"type": "string"}},
     "period": {"type": "string", "default": "1y"}}, ["tickers"])
SCHEMA_OVERVIEW = _s("get_company_overview",
    "Get fundamentals for one stock: P/E ratio, EPS, market cap, 52-week high and low.",
    {"ticker": {"type": "string"}}, ["ticker"])
SCHEMA_STATUS   = _s("get_market_status",
    "Check whether global stock exchanges are currently open or closed.", {}, [])
SCHEMA_MOVERS   = _s("get_top_gainers_losers",
    "Get today's top gaining, top losing, and most actively traded stocks.", {}, [])
SCHEMA_NEWS     = _s("get_news_sentiment",
    "Get latest news headlines and sentiment scores for a stock.",
    {"ticker": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, ["ticker"])
SCHEMA_SQL      = _s("query_local_db",
    "Run a SQL SELECT on stocks.db. Table stocks: ticker, company, sector, industry, market_cap, exchange.",
    {"sql": {"type": "string"}}, ["sql"])

ALL_SCHEMAS = [SCHEMA_TICKERS, SCHEMA_PRICE, SCHEMA_OVERVIEW,
               SCHEMA_STATUS, SCHEMA_MOVERS, SCHEMA_NEWS, SCHEMA_SQL]

ALL_TOOL_FUNCTIONS = {
    "get_tickers_by_sector" : get_tickers_by_sector,
    "get_price_performance"  : get_price_performance,
    "get_company_overview"   : get_company_overview,
    "get_market_status"      : get_market_status,
    "get_top_gainers_losers" : get_top_gainers_losers,
    "get_news_sentiment"     : get_news_sentiment,
    "query_local_db"         : query_local_db,
}

@dataclass
class AgentResult:
    agent_name   : str
    answer       : str
    tools_called : list = field(default_factory=list)
    raw_data     : dict = field(default_factory=dict)
    confidence   : float = 0.0
    issues_found : list = field(default_factory=list)
    reasoning    : str = ""



def run_specialist_agent(agent_name, system_prompt, task,
                          tool_schemas, model, max_iters=8) -> AgentResult:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": task}
    ]
    tools_called = []
    raw_data     = {}

    for _ in range(max_iters):
        kwargs = {"model": model, "messages": messages}
        if tool_schemas:
            kwargs["tools"]       = tool_schemas
            kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**kwargs)
        msg      = response.choices[0].message

        if msg.tool_calls:
            messages.append(msg)
            for tool_call in msg.tool_calls:
                fn_name   = tool_call.function.name
                fn_args   = json.loads(tool_call.function.arguments)
                fn_result = ALL_TOOL_FUNCTIONS[fn_name](**fn_args)
                tools_called.append(fn_name)
                raw_data[fn_name] = fn_result
                messages.append({
                    "role"        : "tool",
                    "tool_call_id": tool_call.id,
                    "content"     : json.dumps(fn_result)
                })
        else:
            return AgentResult(
                agent_name=agent_name, answer=msg.content,
                tools_called=tools_called, raw_data=raw_data
            )

    return AgentResult(
        agent_name=agent_name,
        answer="Max iterations reached without a final answer.",
        tools_called=tools_called, raw_data=raw_data
    )

def run_baseline(question: str, model: str) -> AgentResult:
    return run_specialist_agent(
        agent_name    = "Baseline",
        system_prompt = (
            "You are a financial analyst assistant. "
            "Answer questions based on your training knowledge. "
            "If you are uncertain or do not have current data, "
            "say so honestly rather than guessing."
        ),
        task         = question,
        tool_schemas = [],
        model        = model,
    )

SINGLE_AGENT_PROMPT = """
You are a professional financial analyst assistant with access to real-time
financial data tools. Your job is to answer questions about stocks, sectors,
market performance, and company fundamentals accurately.

ACCURACY RULES:
- Always use tools to fetch real data. Never fabricate or guess stock prices,
  P/E ratios, or any numerical financial data.
- If a tool returns an error or empty data, say so clearly.
- If a ticker is invalid or not found, report it as not found.

MULTI-STEP REASONING:
- Break the question into sub-tasks before calling any tool.
- If asked about a sector, first call get_tickers_by_sector to find tickers,
  then fetch data for them. Never guess ticker symbols.

TOOL SELECTION GUIDE:
- get_company_overview    : P/E ratio, EPS, market cap, 52-week high/low
- get_price_performance   : % price change over a period (1mo/3mo/6mo/ytd/1y)
- get_news_sentiment      : recent news headlines and sentiment scores
- get_top_gainers_losers  : today's biggest movers
- get_market_status       : whether exchanges are open or closed
- get_tickers_by_sector   : find stocks in a sector or industry
- query_local_db          : filter stocks by market cap, exchange using SQL

RESPONSE FORMAT:
- Lead with a direct answer to the question
- Support with specific numbers retrieved from tools
- Be concise and factual
"""

def run_single_agent(question: str, model: str) -> AgentResult:
    return run_specialist_agent(
        agent_name    = "Single Agent",
        system_prompt = SINGLE_AGENT_PROMPT,
        task          = question,
        tool_schemas  = ALL_SCHEMAS,
        model         = model,
        max_iters     = 10,
    )

MARKET_TOOLS      = [SCHEMA_TICKERS, SCHEMA_PRICE, SCHEMA_STATUS, SCHEMA_MOVERS]
FUNDAMENTAL_TOOLS = [SCHEMA_OVERVIEW, SCHEMA_SQL, SCHEMA_TICKERS]
SENTIMENT_TOOLS   = [SCHEMA_NEWS, SCHEMA_SQL, SCHEMA_TICKERS]

MARKET_PROMPT = """
You are a market data specialist. Your job is to retrieve
stock price performance, sector tickers, market status, and top movers.

RULES:
- For sector questions, always use get_tickers_by_sector first,
  then fetch price performance for those tickers.
- Never fabricate price data. If a ticker returns an error,
  report it as unavailable.
- IMPORTANT: Even if the question is not about price data,
  always identify any ticker symbols mentioned in the question.
- If tickers are explicitly mentioned in the question such as AAPL or NVDA,
  list them directly without calling any tools first.
- You MUST always end your response with this exact line no matter what:
  TICKERS IDENTIFIED: TICK1, TICK2, TICK3
- If no tickers are relevant, still write: TICKERS IDENTIFIED: NONE
"""

FUNDAMENTAL_PROMPT = """
You are a fundamentals specialist. Retrieve P/E ratios, EPS, market cap,
and 52-week highs/lows.
- You will be given specific tickers to look up.
- Call get_company_overview for each ticker.
- Never fabricate financial metrics.
"""

SENTIMENT_PROMPT = """
You are a news sentiment specialist. Retrieve recent news headlines
and Bullish/Bearish/Neutral sentiment scores.
- You will be given specific tickers to look up.
- Call get_news_sentiment for each ticker.
- Report the sentiment label and score for each ticker.
"""

AGGREGATOR_PROMPT = """
You are a senior financial analyst. You receive reports from three specialist
agents and synthesise them into one clear final answer.
- Combine all relevant information from the reports.
- Ignore any report that says "No data needed".
- Never fabricate numbers not present in the reports.
- Lead with a direct answer, then support with data.
"""

def extract_tickers(market_answer: str, question: str = "") -> list:
    import re
    for line in market_answer.splitlines():
        if "TICKERS IDENTIFIED:" in line.upper():
            raw     = line.split(":", 1)[1]
            tickers = [t.strip() for t in raw.split(",") if t.strip()]
            if tickers:
                return tickers
    tickers   = re.findall(r'\b([A-Z]{1,5})\b', question)
    stopwords = {"A", "I", "THE", "FOR", "AND", "OR", "OF", "IN", "IS", "BY"}
    return [t for t in tickers if t not in stopwords]


def run_multi_agent(question: str, model: str) -> dict:
    start = time.time()

    market_result = run_specialist_agent(
        agent_name="Market Agent", system_prompt=MARKET_PROMPT,
        task=question, tool_schemas=MARKET_TOOLS, model=model
    )

    tickers = extract_tickers(market_result.answer, question)
    ticker_str = ", ".join(tickers) if tickers else ""

    if ticker_str:
        fundamental_task = (
            f"Original question: {question}\n\n"
            f"The Market Agent identified these tickers: {ticker_str}\n"
            f"Retrieve P/E ratio, EPS, and market cap for each ticker."
        )
        sentiment_task = (
            f"Original question: {question}\n\n"
            f"The Market Agent identified these tickers: {ticker_str}\n"
            f"Retrieve the latest news sentiment for each ticker."
        )
    else:
        fundamental_task = question
        sentiment_task   = question

    agent_results = [market_result]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(run_specialist_agent,
                "Fundamental Agent", FUNDAMENTAL_PROMPT,
                fundamental_task, FUNDAMENTAL_TOOLS, model): "fundamental",
            executor.submit(run_specialist_agent,
                "Sentiment Agent", SENTIMENT_PROMPT,
                sentiment_task, SENTIMENT_TOOLS, model): "sentiment",
        }
        for future in as_completed(futures):
            agent_results.append(future.result())

    combined_report = "\n\n".join([
        f"=== {r.agent_name} Report ===\n{r.answer}"
        for r in agent_results
    ])

    aggregator_result = run_specialist_agent(
        agent_name="Aggregator", system_prompt=AGGREGATOR_PROMPT,
        task=(f"Original question: {question}\n\n"
              f"Specialist reports:\n{combined_report}\n\n"
              f"Synthesise into one final answer."),
        tool_schemas=[], model=model, max_iters=3
    )

    agent_results.append(aggregator_result)

    return {
        "final_answer" : aggregator_result.answer,
        "agent_results": agent_results,
        "elapsed_sec"  : round(time.time() - start, 2),
        "architecture" : "sequential-then-parallel",
    }



def build_question_with_context(history: list, new_question: str) -> str:
    if not history:
        return new_question

    context_lines = ["Previous conversation:"]
    recent = history[-6:]
    for msg in recent:
        role  = "User" if msg["role"] == "user" else "Assistant"
        context_lines.append(f"{role}: {msg['content']}")

    context_lines.append(f"\nNew question: {new_question}")
    context_lines.append(
        "\nIMPORTANT: Use the conversation above to resolve any pronouns "
        "or references (e.g. 'that', 'it', 'the two', 'both') in the new question."
    )
    return "\n".join(context_lines)



st.set_page_config(
    page_title="MP3 FinTech Agent",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MP3 FinTech AI Agent")
st.caption("Agentic AI for Financial Analysis")

with st.sidebar:
    st.header("Settings")

    agent_choice = st.selectbox(
        "Agent Architecture",
        options=["Single Agent", "Multi Agent"],
        index=0
    )

    model_choice = st.selectbox(
        "Model",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0
    )

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Architecture: sequential-then-parallel")
    st.caption(f"Active model: {model_choice}")
    st.caption(f"Active agent: {agent_choice}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        safe_content = msg["content"].replace("$", r"\$")
        st.markdown(safe_content)
        if "metadata" in msg:
            st.caption(msg["metadata"])

if prompt := st.chat_input("Ask a financial question..."):

    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append({
        "role"   : "user",
        "content": prompt
    })

    question_with_context = build_question_with_context(
        st.session_state.messages[:-1],  # history before this message
        prompt
    )

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if agent_choice == "Single Agent":
                    result  = run_single_agent(question_with_context, model_choice)
                    answer  = result.answer
                    tools   = result.tools_called
                    meta    = (f"**Architecture:** Single Agent  |  "
                               f"**Model:** {model_choice}  |  "
                               f"**Tools used:** {', '.join(tools) if tools else 'none'}")

                else:
                    result  = run_multi_agent(question_with_context, model_choice)
                    answer  = result["final_answer"]
                    all_tools = [
                        t for r in result["agent_results"]
                        for t in r.tools_called
                    ]
                    elapsed = result["elapsed_sec"]
                    meta    = (f"**Architecture:** Multi Agent ({result['architecture']})  |  "
                               f"**Model:** {model_choice}  |  "
                               f"**Tools used:** {', '.join(dict.fromkeys(all_tools)) if all_tools else 'none'}  |  "
                               f"**Time:** {elapsed}s")

                safe_answer = answer.replace("$", r"\$")
                st.markdown(safe_answer)
                st.caption(meta)

                st.session_state.messages.append({
                    "role"    : "assistant",
                    "content" : answer,
                    "metadata": meta
                })

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role"   : "assistant",
                    "content": error_msg
                })