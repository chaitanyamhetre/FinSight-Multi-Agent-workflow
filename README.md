# 📈 FinSight: AI-Powered Investment Analyst

> A multi-agent financial research system built with LangGraph, RAG, Groq LLaMA, and Streamlit.  
> Generates professional investment memos in minutes by orchestrating 4 specialised AI agents.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?style=flat-square&logo=streamlit)
![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 🎯 What it does

FinSight takes a stock ticker (e.g. `AAPL`, `TSLA`) and automatically:

1. **Fetches & analyses** the latest news headlines via DuckDuckGo
2. **Retrieves insights** from the company's latest SEC 10-K, fetched on demand from EDGAR for any ticker, using section-aware hybrid RAG with citations
3. **Pulls live financials** — price, P/E, margins, growth, ratios via yfinance
4. **Writes a structured investment memo** with executive summary, risks, valuation, and Buy/Hold/Sell recommendation

All via a clean Streamlit UI with metric cards, tabs, and a follow-up Q&A chat interface.

---

## 🏗️ Architecture

```
                    User Input (Ticker)
                             │
                             ▼
┌─────────────────────────────────────────────────────┐
│                  LangGraph Pipeline                 │
│                                                     │
│  ┌──────────────┐    ┌──────────────┐               │
│  │ News Fetcher │───▶│  RAG Agent  │               │
│  │ DuckDuckGo   │    │ FAISS + 10-K │               │
│  └──────────────┘    └──────┬───────┘               │
│                             │                       │
│                      ┌──────▼───────┐               │
│                      │   Analyst    │               │
│                      │   yfinance   │               │
│                      └──────┬───────┘               │
│                             │                       │
│                      ┌──────▼───────┐               │
│                      │    Report    │               │
│                      │    Writer    │               │
│                      └──────┬───────┘               │
└─────────────────────────────┼───────────────────────┘
                              │
                              ▼
                  Investment Memo (Markdown)
```

| Agent | Tool | Output |
|---|---|---|
| News Fetcher | DuckDuckGo Search | Raw headlines + sentiment analysis |
| RAG Agent | EDGAR 10-K + hybrid search (FAISS + BM25 + reranker) | Cited insights from the latest 10-K |
| Analyst Agent | yfinance + Groq | Financial ratios + LLM interpretation |
| Report Writer | Groq LLaMA 3.3 70B | Full investment memo in markdown |

---

## 🖥️ Streamlit UI

| Tab | Content |
|---|---|
| 📝 Investment Memo | Full structured memo with download button |
| 📊 Financial Ratios | Valuation, profitability, liquidity, growth metrics |
| 📰 News & Sentiment | Headlines + AI sentiment breakdown |
| 💬 Ask FinSight | RAG-powered follow-up Q&A chat over the 10-K |

---

## 🚀 Quick Start

### Prerequisites
- Google Colab (recommended) or local Python 3.10+
- [Groq API key](https://console.groq.com) (free)
- [ngrok account](https://dashboard.ngrok.com) (free, for Colab only)
- Apple and/or Tesla 10-K PDF files saved to Google Drive

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/finsight.git
cd finsight
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your SEC contact (no index to build)
10-Ks are fetched from SEC EDGAR the first time a ticker is analysed, then chunked,
embedded and cached under `./.finsight_cache/<TICKER>/`. SEC's fair-access policy
requires a User-Agent with your contact email:
```bash
export SEC_USER_AGENT="Your Name you@example.com"
export GROQ_API_KEY="gsk_..."
python cli.py --ingest NVDA     # optional smoke test: fetch, parse, index, sample retrievals
```
The first run for a ticker downloads the filing and the BGE models (a few minutes on CPU);
later runs load the cache. After 30 days EDGAR is re-checked for a newer 10-K.

### 4. Launch the Streamlit app (Colab)
```python
from pyngrok import ngrok
import subprocess, time

ngrok.set_auth_token("YOUR_NGROK_TOKEN")   # from dashboard.ngrok.com

subprocess.Popen([
    "streamlit", "run", "/content/drive/MyDrive/FinSight/app.py",
    "--server.port=8501", "--server.headless=true"
])
time.sleep(4)
tunnel = ngrok.connect(8501)
print("🌐 Live at:", tunnel.public_url)
```

Then open the URL, paste your **Groq API key** in the sidebar, select a ticker, and click **Run FinSight Analysis**.

---

## 📁 Project Structure

```
finsight/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── src/
    ├── config.py
    ├── embeddings.py
    ├── workflow.py
    └── agents/
        ├── news_agent.py
        ├── rag_agent.py
        ├── analyst_agent.py
        └── report_agent.py
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq — LLaMA 3.3 70B Versatile |
| Orchestration | LangGraph (StateGraph) |
| Filings | SEC EDGAR (ticker -> CIK -> latest 10-K), parsed with BeautifulSoup |
| Retrieval | Hybrid: FAISS (BGE `bge-base-en-v1.5`) + BM25, Reciprocal Rank Fusion, `bge-reranker-base` |
| Live data | yfinance |
| News search | DuckDuckGo (LangChain tool) |
| Frontend | Streamlit |
| Deployment | Streamlit Cloud / ngrok (Colab) |

---

## 🔧 Configuration

| Parameter | Where | Description |
|---|---|---|
| `GROQ_API_KEY` | Sidebar / env var | Your Groq API key |
| `SEC_USER_AGENT` | Sidebar / env var | Contact string required by SEC EDGAR |
| Ticker | Sidebar | Stock ticker symbol |

RAG works for any ticker that files a 10-K with the SEC. Foreign private issuers (20-F/40-F) have
no 10-K: the memo then says the annual-report section is unavailable and continues with news and
live data. Live data works for any valid yfinance ticker.

---

## 📋 Process Followed

| Day | Phase | What was built |
|---|---|---|
| 1 | Environment | Colab setup, Groq connection, LLaMA test |
| 2 | Skeleton | LangGraph StateGraph, 4 node stubs, AgentState |
| 3 | RAG | PDF ingestion, chunking, FAISS index build |
| 4 | RAG | Retrieval chain, filtered Q&A, node integration |
| 5 | Analyst | Live stock data via yfinance |
| 6 | Analyst | Financial ratio calculation + LLM interpretation |
| 7 | News | DuckDuckGo news fetch + sentiment analysis |
| 8 | Report | Investment memo generation with prompt templates |
| 9 | UI | Streamlit frontend — sidebar, metrics, tabs, chat |
| 10 | Deploy | README, requirements, GitHub, Streamlit Cloud |

---

## 📸 App Screenshots & Feature Walkthrough

> All screenshots below are from a live AAPL analysis run on the deployed app.

---

### 🏠 Dashboard — Live Metric Cards + Investment Memo

![Investment Memo](screenshots/01_app.png)

After clicking **Run FinSight Analysis**, the dashboard instantly populates with 5 live metric cards pulled from yfinance:

| Metric | AAPL Example |
|---|---|
| Current Price | $307.34 |
| Market Cap | $4.51T |
| P/E (Trailing) | 37.16 |
| Profit Margin | 27.15% |
| Revenue Growth | 16.6% ▲ |

Below the cards, the **Investment Memo tab** renders the full AI-generated report with 7 structured sections — Executive Summary, Company Overview, Financial Health, News & Sentiment, Risks, Valuation Assessment, and Recommendation. A **Download Memo** button lets you save the report as a `.md` file.

---

### 📊 Financial Ratios Tab

![Financial Ratios](screenshots/01-fin-ratio.png)

A structured breakdown of all key financial ratios across 4 categories, displayed as clean metric grids:

**Valuation** — P/E Trailing (37.16), P/E Forward (31.99), Price/Book (42.33), Price/Sales (10.0), EV/EBITDA (28.32)

**Profitability** — Profit Margin (27.15%), Operating Margin (32.27%), ROE (141.47%), ROA (26.23%)

**Liquidity & Leverage** — Current Ratio (1.07), Quick Ratio (0.91), Debt/Equity (79.55)

**Growth & Dividend** — Revenue Growth, Earnings Growth, Dividend Yield

Below the grids, Groq LLaMA provides a **plain-language interpretation** of the ratios — assessing valuation, profitability, risk, and delivering a one-line verdict (Strong / Neutral / Weak).

---

### 📰 News & Sentiment Tab

![News and Sentiment](screenshots/03-news.png)

The **NewsAgent** fetches the latest headlines via DuckDuckGo and splits the output into two sections:

- **Raw Headlines** — live snippet of news results for the ticker
- **Sentiment Analysis** — structured LLM breakdown including:
  - Overall sentiment (Positive / Negative / Neutral)
  - Key themes (e.g. stock price surge, iPhone 17 launch, strategic extensions)
  - Major events and announcements
  - Short-term price impact assessment

In the AAPL example, the agent identified a **positive sentiment** driven by Apple's stock comeback in late 2025, game-changing product innovations, and bullish investor outlook.

---

### 💬 Ask FinSight — RAG Chat Interface

![Ask FinSight](screenshots/04-askfin.png)

A conversational Q&A interface powered by **RAG over the 10-K annual report**. Users can either click a suggested question or type their own query in the chat input.

**Suggested questions include:**
- What are the main revenue segments for AAPL?
- What risks does AAPL highlight in its 10-K?
- How has AAPL's cash flow changed year over year?
- What is AAPL's strategy for the next 3 years?

Answers are grounded in the company's actual 10-K using hybrid retrieval, and each cites its passages as `[S#]` with the 10-K item and approximate page.

---

### ✅ Recommendation — Valuation & Final Verdict

![Recommendation](screenshots/05-recommendation.png)

The final section of the Investment Memo delivers a **data-driven Buy / Hold / Sell recommendation**. For AAPL the analysis concluded:

- **Valuation Assessment** — trailing P/E of 37.16 and price-to-book of 42.33 indicate a premium valuation, justified by strong growth prospects and brand strength. Target price: **$325** (based on forward P/E of 32.5 and 15% growth rate)
- **Risks identified** — macroeconomic exposure, debt issuance limitations, reduced liquidity, high debt-to-equity ratio
- **Recommendation: BUY** — exceptional profitability, innovative product pipeline, and competitive moat outweigh valuation concerns. Target price of $325 represents a **5.5% upside** from $307.34

---

> 💡 **Tip:** The first analysis of a new ticker is slower because the 10-K is downloaded and indexed once; after that it is served from the local cache.

---

## Agentic workflow (v2)

The pipeline is a LangGraph state graph with routing, parallel fan-out and a
self-correction loop, not a fixed sequence.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	router(router)
	news_fetcher(news_fetcher)
	rag_agent(rag_agent)
	analyst_agent(analyst_agent)
	report_writer(report_writer)
	critic(critic)
	__end__([<p>__end__</p>]):::last
	__start__ --> router;
	analyst_agent --> report_writer;
	news_fetcher --> report_writer;
	rag_agent --> report_writer;
	report_writer --> critic;
	router -.-> news_fetcher;
	router -.-> rag_agent;
	router -.-> analyst_agent;
	router -.-> report_writer;
	critic -. revise .-> report_writer;
	critic -. end .-> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Node | Role |
|---|---|
| `router` | Supervisor. No query means full memo. A specific question means an LLM picks the minimum agents. Deterministic guards skip RAG for tickers without an indexed 10-K. |
| `news_fetcher` / `rag_agent` / `analyst_agent` | Selected agents run **in parallel**. Each catches its own failure and records it in state, so the memo notes the gap instead of crashing. `analyst_agent` retries yfinance with backoff. |
| `report_writer` | Writes the 7-section memo, or a short answer to the user's question. |
| `critic` | Checks sections are present, finds numbers not present in any source, and runs an LLM review against the sources. Rejected drafts go back to the writer with concrete issues, up to `max_revisions`. |

Every node appends to `state["trace"]` (node, status, seconds, note), which the
UI shows under "Agent run details" and which later feeds latency/failure metrics.

```bash
python cli.py AAPL                                      # full memo
python cli.py AAPL --query "What are the main risks?"   # routed question
python cli.py --graph                                   # print the Mermaid diagram
pytest tests                                            # orchestration tests (no API keys)
```

## Retrieval pipeline (v3)

```
ticker ─► EDGAR (CIK, latest 10-K) ─► parse HTML ─► section-aware chunks ─► embed ─► cache
                                         │                 │
                                  Items 1, 1A, 7, 8...   header + metadata per chunk
                                  page breaks, tables    (ticker, FY, item, page, URL)

question ─┬─► dense (FAISS, BGE) ──┐
          └─► BM25 (exact terms) ──┴─► RRF fusion ─► cross-encoder rerank ─► top-k ─► LLM with [S#] citations
```

| Piece | What it does |
|---|---|
| `src/rag/edgar.py` | Ticker -> CIK -> latest original 10-K. Sends the required User-Agent, throttles requests, retries on 429/5xx. |
| `src/rag/parser.py` | Cleans inline-XBRL HTML, renders tables as `cell \| cell` rows, splits into 10-K items, estimates pages from CSS page breaks. |
| `src/rag/chunker.py` | Chunks never cross a section boundary; each chunk has a context header and full metadata. |
| `src/rag/retriever.py` | Dense + BM25 -> Reciprocal Rank Fusion -> optional cross-encoder rerank. Optional section filter, widened automatically if it matches nothing. |
| `src/rag/service.py` | Fetch/parse/chunk/embed once per ticker, cache on disk, refresh after `filing_ttl_days`, fall back to the cache if EDGAR is unreachable. |
| `src/agents/rag_agent.py` | **Memo:** one targeted query per topic (segments, performance, cash flow, risks, strategy), each restricted to the 10-K items where that topic lives. **Question:** hybrid search. Both return cited answers with a SOURCES list. |

Page numbers are approximate: they come from the filing's CSS page breaks, not printed folios.
If a filing has no page breaks, citations show the section only.

## Evaluation (`evals/`)

Retrieval metrics (hit@k, MRR, evidence recall) across dense / BM25 / hybrid / hybrid+rerank, chunk size
and embedding model; Ragas generation metrics; end-to-end pipeline checks (cost, latency, citation
validity, critic loop, no-RAG baseline); and router accuracy. Everything runs on real filings and gold
questions you approve. See [`evals/README.md`](evals/README.md) for the workflow.
