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
                "feed": "google-news",
            })
            if len(out) >= max_items:
                break
    except Exception:
        return out  # partial results are fine; never raise
    return out


# ── General Indian market feeds (keyless RSS, fetched ONCE per run) ──
# Verified 2026-09-21 (all HTTP 200, fresh <48h items from a datacenter IP).
# Dropped candidates (do NOT re-add without checking):
#   moneycontrol latestnews.xml — resolves but STALE (items from Apr 2024)
#   moneycontrol marketnews.xml / stocks.xml — HTTP 503
#   moneycontrol economy.xml — HTTP 502
#   economictimes markets/rss.cms, markets/stocks/rss.cms — bot-blocked
#       (returns an HTML error page with HTTP 200)
#   business-standard.com/rss/markets-106.rss — 403 bot-block
#   financialexpress.com market pages — no native RSS (redirects to HTML)
GENERAL_FEEDS = [
    {"name": "livemint-markets",
     "url": "https://www.livemint.com/rss/markets",
     "outlet": "livemint.com",
     "tier": "primary"},
    {"name": "businessline-markets",
     "url": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
     "outlet": "thehindubusinessline.com",
     "tier": "primary"},
    {"name": "ndtvprofit-latest",
     "url": "https://feeds.feedburner.com/ndtvprofit-latest",
     "outlet": "ndtvprofit.com",
     "tier": "primary"},
]

_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def fetch_general_feeds(health=None, max_items: int = 60) -> list[dict]:
    """Fetch each general market feed once. Returns headline dicts with
    'feed' set to the feed name. Records per-feed ok/failed into the health
    tracker (if given). A dead feed never breaks the run — it's skipped."""
    out: list[dict] = []
    for feed in GENERAL_FEEDS:
        name = feed.get("name", "?")
        try:
            resp = requests.get(feed["url"], timeout=20,
                                headers={"User-Agent": _UA})
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
            entries = getattr(parsed, "entries", []) or []
            n = 0
            for e in entries[:max_items]:
                title = _clean(getattr(e, "title", ""))
                if not title:
                    continue
                out.append({
                    "title": title,
                    "source": feed.get("outlet", name),
                    "link": getattr(e, "link", "") or "",
                    "published": getattr(e, "published", ""),
                    "tier": feed.get("tier", "primary"),
                    "feed": name,
                })
                n += 1
            if health is not None:
                health.record("news_" + name.replace("-", "_"), n > 0,
                              item=name,
                              reason="" if n else "no entries parsed")
        except Exception as ex:
            if health is not None:
                try:
                    health.record("news_" + name.replace("-", "_"), False,
                                  item=name,
                                  reason=type(ex).__name__)
                except Exception:
                    pass
    return out


_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(s: str) -> set[str]:
    return set(_WORD_RE.findall((s or "").lower()))


def filter_by_keywords(headlines: list[dict],
                       keywords: list[str]) -> list[dict]:
    """Keep headlines mentioning the company: every word of at least one
    keyword must appear as a whole word in the title. Whole-word matching
    avoids 'itc' matching 'critical'. Never raises."""
    try:
        kws = [k for k in (keywords or []) if k]
        if not kws:
            return []
        kw_sets = [_words(k) for k in kws]
        kw_sets = [s for s in kw_sets if s]
        out = []
        for h in headlines or []:
            tw = _words(str(h.get("title", "")))
            if any(ks <= tw for ks in kw_sets):
                out.append(h)
        return out
    except Exception:
        return []


def _norm_title(t: str) -> str:
    return "".join(_WORD_RE.findall((t or "").lower()))


def dedup(headlines: list[dict]) -> list[dict]:
    """Drop duplicate headlines by normalized title. When two copies of the
    same story exist, keep the one with a publisher name. Never raises."""
    try:
        seen: dict[str, dict] = {}
        for h in headlines or []:
            key = _norm_title(str(h.get("title", "")))
            if not key:
                continue
            prev = seen.get(key)
            if prev is None:
                seen[key] = h
            elif not str(prev.get("source", "")) and h.get("source"):
                seen[key] = h  # prefer the copy that names its publisher
        return list(seen.values())
    except Exception:
        return list(headlines or [])
