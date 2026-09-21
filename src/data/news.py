"""Indian-edition Google News RSS headlines, filtered to an allowlist of
Indian business outlets. Failure-safe: returns [] on any error.

Note: Google News RSS wraps article URLs as news.google.com redirect links,
so the publisher is matched on the feed's <source> element (e.g.
"Moneycontrol.com", "The Economic Times"), with link-domain matching as a
fallback.
"""
from __future__ import annotations

import html
import re
import urllib.parse

import feedparser
import requests

RSS_URL = ("https://news.google.com/rss/search?q={q}"
           "&hl=en-IN&gl=IN&ceid=IN:en")

# Explicit source-name keywords → outlet domain (for names that don't
# resemble the domain, e.g. "The Economic Times" vs economictimes...).
OUTLET_KEYWORDS = {
    "moneycontrol": "moneycontrol.com",
    "economic times": "economictimes.indiatimes.com",
    "livemint": "livemint.com",
    "business standard": "business-standard.com",
    "financial express": "financialexpress.com",
    "ndtv profit": "ndtvprofit.com",
    "reuters": "reuters.com",
    "bloomberg": "bloomberg.com",
}

_CLEAN_RE = re.compile(r"<[^>]+>")
_NONAZ = re.compile(r"[^a-z]")


def _clean(text: str) -> str:
    text = _CLEAN_RE.sub(" ", text or "")
    return html.unescape(text).strip()


def _norm(s: str) -> str:
    return _NONAZ.sub("", (s or "").lower())


def _domain(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).netloc.lower()
    except Exception:
        return ""


def _outlet_keywords(outlet: str) -> list[str]:
    """Candidate source-name keywords for an outlet domain."""
    kws = [kw for kw, dom in OUTLET_KEYWORDS.items() if dom == outlet]
    kws.append(outlet.split(".")[0])  # generic: first domain label
    return kws


def _tier_for(source_name: str, link: str, primary: list[str],
              secondary: list[str]) -> tuple[str | None, str]:
    """Returns (tier, display_domain); tier None when not allowlisted."""
    name = _norm(source_name)
    dom = _domain(link)
    for tier, outlets in (("primary", primary), ("secondary", secondary)):
        for outlet in outlets or []:
            if any(_norm(kw) and _norm(kw) in name
                   for kw in _outlet_keywords(outlet)):
                return tier, outlet
        for outlet in outlets or []:  # fallback: raw article domain
            if outlet and outlet in dom:
                return tier, outlet
    return None, dom


def fetch_headlines(query: str, primary: list[str], secondary: list[str],
                    max_items: int = 12) -> list[dict]:
    """Return [{'title', 'source', 'link', 'published', 'tier'}] newest first."""
    out: list[dict] = []
    try:
        url = RSS_URL.format(q=urllib.parse.quote_plus(query))
        resp = requests.get(url, timeout=15,
                            headers={"User-Agent": "bharat-trader/1.0"})
        resp.raise_for_status()
        feed = feedparser.parse(resp.content)
        entries = getattr(feed, "entries", []) or []
        for e in entries[: max_items * 3]:  # over-fetch, then filter
            link = getattr(e, "link", "") or ""
            src_name = _clean(
                getattr(getattr(e, "source", None), "title", ""))
            tier, outlet_dom = _tier_for(src_name, link, primary, secondary)
            if tier is None:
                continue  # not an allowlisted outlet — skip
            title = _clean(getattr(e, "title", ""))
            if not title:
                continue
            out.append({
                "title": title,
                "source": src_name or outlet_dom,
                "link": link,
                "published": getattr(e, "published", ""),
                "tier": tier,
            })
            if len(out) >= max_items:
                break
    except Exception:
        return out  # partial results are fine; never raise
    return out
