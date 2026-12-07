"""
FinSight — SEC EDGAR client

Resolves a ticker to its most recent 10-K and downloads the primary document.

  ticker ──► CIK            https://www.sec.gov/files/company_tickers.json
  CIK    ──► latest 10-K    https://data.sec.gov/submissions/CIK##########.json
  filing ──► HTML document  https://www.sec.gov/Archives/edgar/data/<cik>/<acc>/<doc>

SEC fair-access rules: send a descriptive User-Agent with contact info and stay
under 10 requests/second. Both are enforced here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import requests


class FilingNotFound(Exception):
    """No suitable 10-K exists on EDGAR for this ticker (e.g. foreign filer, new IPO)."""


@dataclass(frozen=True)
class FilingRef:
    ticker:      str
    cik:         int
    company:     str
    accession:   str          # e.g. 0000320193-24-000123
    form:        str
    filing_date: str          # YYYY-MM-DD
    report_date: str          # fiscal period end, YYYY-MM-DD
    primary_doc: str

    @property
    def url(self) -> str:
        acc = self.accession.replace("-", "")
        return f"https://www.sec.gov/Archives/edgar/data/{self.cik}/{acc}/{self.primary_doc}"

    @property
    def fiscal_year(self) -> str:
        return (self.report_date or self.filing_date)[:4]


class EdgarClient:
    TICKERS_URL     = "https://www.sec.gov/files/company_tickers.json"
    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

    def __init__(
        self,
        user_agent:   str,
        session:      Optional[requests.Session] = None,
        min_interval: float = 0.15,
        retries:      int = 3,
    ):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC EDGAR requires a descriptive User-Agent that includes a contact "
                "email, e.g. 'Jane Doe jane@example.com'. Set SEC_USER_AGENT "
                "(or enter it in the sidebar)."
            )
        self.user_agent   = user_agent
        self.session      = session or requests.Session()
        self.min_interval = min_interval
        self.retries      = retries
        self._last_call   = 0.0
        self._ticker_map: Optional[dict] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def resolve_ticker(self, ticker: str) -> tuple[int, str]:
        """Return (cik, company_name). Raises FilingNotFound for unknown tickers."""
        if self._ticker_map is None:
            data = self._get(self.TICKERS_URL).json()
            self._ticker_map = {
                row["ticker"].upper(): (int(row["cik_str"]), row["title"])
                for row in data.values()
            }
        key = ticker.upper().strip().replace(".", "-")     # BRK.B -> BRK-B
        if key not in self._ticker_map:
            raise FilingNotFound(f"Ticker '{ticker}' not found in the SEC company list.")
        return self._ticker_map[key]

    def latest_10k(self, ticker: str) -> FilingRef:
        """Most recent original 10-K (amendments and other forms are ignored)."""
        cik, company = self.resolve_ticker(ticker)
        data   = self._get(self.SUBMISSIONS_URL.format(cik=cik)).json()
        recent = data.get("filings", {}).get("recent", {})
        forms  = recent.get("form", [])
        for i, form in enumerate(forms):                    # newest first
            if form == "10-K":
                return FilingRef(
                    ticker=ticker.upper().strip(),
                    cik=cik,
                    company=data.get("name") or company,
                    accession=recent["accessionNumber"][i],
                    form=form,
                    filing_date=recent["filingDate"][i],
                    report_date=recent.get("reportDate", [""] * len(forms))[i],
                    primary_doc=recent["primaryDocument"][i],
                )
        raise FilingNotFound(
            f"No 10-K found on EDGAR for {ticker} ({company}). "
            "Foreign private issuers file 20-F/40-F instead."
        )

    def download(self, ref: FilingRef) -> str:
        """Download the filing's primary HTML document."""
        resp = self._get(ref.url, allow_404=True)
        if resp.status_code == 404:
            raise FilingNotFound(f"Filing document not found: {ref.url}")
        content = getattr(resp, "content", None)
        return content.decode("utf-8", errors="replace") if content is not None else resp.text

    # ── Internals ─────────────────────────────────────────────────────────────

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _get(self, url: str, allow_404: bool = False):
        headers = {"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"}
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, headers=headers, timeout=30)
            except requests.RequestException as e:
                last_exc = e
            else:
                if resp.status_code == 404 and allow_404:
                    return resp
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_exc = requests.HTTPError(f"{resp.status_code} for {url}")
                else:
                    resp.raise_for_status()
                    return resp
            time.sleep(1.5 * attempt)
        raise requests.RequestException(f"EDGAR request failed after {self.retries} attempts: {last_exc}")
