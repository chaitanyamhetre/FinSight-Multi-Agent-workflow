"""
FinSight — Analyst Agent

Responsibilities:
  1. Pull live stock data and financial ratios via yfinance
  2. Format them into a structured string
  3. Ask Groq LLaMA for a plain-language interpretation
  4. Return the combined financial analysis block
"""

from __future__ import annotations

import time

import yfinance as yf
from langchain_groq import ChatGroq

from src.config import FinSightConfig


class DataUnavailable(Exception):
    """yfinance returned no usable data after all retries."""


class AnalystAgent:
    """Fetches live financials, calculates ratios, and generates an LLM interpretation."""

    def __init__(self, llm: ChatGroq, config: FinSightConfig):
        self.llm    = llm
        self.config = config

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, ticker: str) -> str:
        """Formatted text block (see analyse() for the structured version)."""
        return self.analyse(ticker)["text"]

    def analyse(self, ticker: str) -> dict:
        """
        One yfinance fetch (with retries) -> everything the UI and report need.

        Returns:
            {"text": str, "stock_data": dict, "ratios": dict}

        Raises:
            DataUnavailable if yfinance returns nothing usable after retries.
        """
        print(f"  [AnalystAgent] Pulling live data for {ticker}...")
        info       = self._fetch_info(ticker)
        stock_data = self._get_stock_data(ticker, info)
        ratios     = self._calculate_ratios(info)

        formatted_data   = self._format_stock_data(stock_data)
        formatted_ratios = self._format_ratios(ticker, ratios)
        llm_summary      = self._get_llm_interpretation(ticker, formatted_ratios)

        text = (
            f"{formatted_data}\n\n"
            f"{formatted_ratios}\n\n"
            f"LLM INTERPRETATION:\n{llm_summary}"
        )
        return {"text": text, "stock_data": stock_data, "ratios": ratios}

    def get_raw_stock_data(self, ticker: str) -> dict:
        """Raw stock data dict (kept for backwards compatibility)."""
        return self._get_stock_data(ticker, self._fetch_info(ticker))

    def get_raw_ratios(self, ticker: str) -> dict:
        """Raw ratios dict (kept for backwards compatibility)."""
        return self._calculate_ratios(self._fetch_info(ticker))

    # ── Private: data fetching ────────────────────────────────────────────────

    def _fetch_info(self, ticker: str) -> dict:
        """yfinance .info with retry + backoff; validates the payload."""
        attempts = self.config.fetch_retries + 1
        last_err = "empty response"
        for attempt in range(1, attempts + 1):
            try:
                info = yf.Ticker(ticker).info
                if info and (info.get("currentPrice") or info.get("marketCap")):
                    return info
                last_err = "no price / market cap in response"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
            if attempt < attempts:
                wait = self.config.fetch_backoff_s * attempt
                print(f"  [AnalystAgent] attempt {attempt} failed ({last_err}); retry in {wait:.1f}s")
                time.sleep(wait)
        raise DataUnavailable(f"yfinance data for {ticker} unavailable: {last_err}")

    def _get_stock_data(self, ticker: str, info: dict) -> dict:
        return {
            "ticker":           ticker,
            "company_name":     info.get("longName", "N/A"),
            "current_price":    info.get("currentPrice", "N/A"),
            "market_cap":       info.get("marketCap", "N/A"),
            "pe_ratio":         info.get("trailingPE", "N/A"),
            "forward_pe":       info.get("forwardPE", "N/A"),
            "revenue":          info.get("totalRevenue", "N/A"),
            "net_income":       info.get("netIncomeToCommon", "N/A"),
            "debt_to_equity":   info.get("debtToEquity", "N/A"),
            "return_on_equity": info.get("returnOnEquity", "N/A"),
            "profit_margin":    info.get("profitMargins", "N/A"),
            "52_week_high":     info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low":      info.get("fiftyTwoWeekLow", "N/A"),
        }

    def _calculate_ratios(self, info: dict) -> dict:
        ratios = {}
        try:
            # Missing fields are left OUT of the dict (rendered as "N/A")
            # instead of being silently turned into 0.
            def _r(key, multiplier=1):
                val = info.get(key)
                return None if val is None else round(val * multiplier, 2)

            ratios["pe_ratio"]         = _r("trailingPE")
            ratios["forward_pe"]       = _r("forwardPE")
            ratios["price_to_book"]    = _r("priceToBook")
            ratios["price_to_sales"]   = _r("priceToSalesTrailing12Months")
            ratios["ev_to_ebitda"]     = _r("enterpriseToEbitda")
            ratios["profit_margin"]    = _r("profitMargins",    100)
            ratios["operating_margin"] = _r("operatingMargins", 100)
            ratios["roe"]              = _r("returnOnEquity",   100)
            ratios["roa"]              = _r("returnOnAssets",   100)
            ratios["current_ratio"]    = _r("currentRatio")
            ratios["quick_ratio"]      = _r("quickRatio")
            ratios["debt_to_equity"]   = _r("debtToEquity")
            ratios["revenue_growth"]   = _r("revenueGrowth",   100)
            ratios["earnings_growth"]  = _r("earningsGrowth",  100)
            ratios["dividend_yield"]   = _r("dividendYield",   100)
            ratios = {k: v for k, v in ratios.items() if v is not None}
        except Exception as e:
            print(f"  [AnalystAgent] Ratio calculation warning: {e}")
        return ratios

    # ── Private: formatting ───────────────────────────────────────────────────

    def _format_stock_data(self, data: dict) -> str:
        def _fmt(v):
            if isinstance(v, (int, float)):
                if v >= 1e12: return f"${v / 1e12:.2f}T"
                if v >= 1e9:  return f"${v / 1e9:.2f}B"
                if v >= 1e6:  return f"${v / 1e6:.2f}M"
                return f"${v:,.0f}"
            return str(v)

        return (
            f"Company: {data['company_name']} ({data['ticker']})\n"
            f"Current Price:    ${data['current_price']}\n"
            f"Market Cap:       {_fmt(data['market_cap'])}\n"
            f"P/E (Trailing):   {data['pe_ratio']}\n"
            f"P/E (Forward):    {data['forward_pe']}\n"
            f"Total Revenue:    {_fmt(data['revenue'])}\n"
            f"Net Income:       {_fmt(data['net_income'])}\n"
            f"Debt / Equity:    {data['debt_to_equity']}\n"
            f"Return on Equity: {data['return_on_equity']}\n"
            f"Profit Margin:    {data['profit_margin']}\n"
            f"52-Week High:     ${data['52_week_high']}\n"
            f"52-Week Low:      ${data['52_week_low']}"
        )

    def _format_ratios(self, ticker: str, r: dict) -> str:
        return f"""Financial Ratio Analysis — {ticker}

VALUATION:
  P/E Ratio (Trailing):     {r.get('pe_ratio', 'N/A')}
  P/E Ratio (Forward):      {r.get('forward_pe', 'N/A')}
  Price to Book:            {r.get('price_to_book', 'N/A')}
  Price to Sales:           {r.get('price_to_sales', 'N/A')}
  EV / EBITDA:              {r.get('ev_to_ebitda', 'N/A')}

PROFITABILITY:
  Profit Margin:            {r.get('profit_margin', 'N/A')}%
  Operating Margin:         {r.get('operating_margin', 'N/A')}%
  Return on Equity (ROE):   {r.get('roe', 'N/A')}%
  Return on Assets (ROA):   {r.get('roa', 'N/A')}%

LIQUIDITY:
  Current Ratio:            {r.get('current_ratio', 'N/A')}
  Quick Ratio:              {r.get('quick_ratio', 'N/A')}

LEVERAGE:
  Debt to Equity:           {r.get('debt_to_equity', 'N/A')}

GROWTH:
  Revenue Growth:           {r.get('revenue_growth', 'N/A')}%
  Earnings Growth:          {r.get('earnings_growth', 'N/A')}%

DIVIDEND:
  Dividend Yield:           {r.get('dividend_yield', 'N/A')}%"""

    # ── Private: LLM interpretation ───────────────────────────────────────────

    def _get_llm_interpretation(self, ticker: str, formatted_ratios: str) -> str:
        prompt = f"""
You are a senior financial analyst. Analyse the following financial ratios for {ticker}
and provide a plain-language interpretation.

{formatted_ratios}

Provide:
1. Overall financial health assessment (1-2 sentences)
2. Valuation assessment — is the stock cheap or expensive?
3. Profitability assessment — how efficient is the company?
4. Risk assessment — any red flags in liquidity or leverage?
5. One-line verdict: Strong / Neutral / Weak
""".strip()
        return self.llm.invoke(prompt).content
