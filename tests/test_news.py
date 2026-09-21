"""Tests for the news agent (offline — synthetic headlines only)."""
from src.agents import news_agent
from src.data.news import _tier_for

PRIMARY = ["moneycontrol.com", "economictimes.indiatimes.com", "livemint.com",
           "business-standard.com", "financialexpress.com", "ndtvprofit.com"]
SECONDARY = ["reuters.com", "bloomberg.com"]


def _h(title, tier="primary", source="Moneycontrol.com"):
    return {"title": title, "source": source, "link": "x",
            "published": "", "tier": tier}


def test_tier_matching_source_names():
    p, s = PRIMARY, SECONDARY
    g = "https://news.google.com/rss/articles/x"
    assert _tier_for("Moneycontrol.com", g, p, s)[0] == "primary"
    assert _tier_for("The Economic Times", g, p, s)[0] == "primary"
    assert _tier_for("Livemint", g, p, s)[0] == "primary"
    assert _tier_for("Business Standard", g, p, s)[0] == "primary"
    assert _tier_for("Financial Express", g, p, s)[0] == "primary"
    assert _tier_for("NDTV Profit", g, p, s)[0] == "primary"
    assert _tier_for("Reuters", g, p, s)[0] == "secondary"
    assert _tier_for("Bloomberg", g, p, s)[0] == "secondary"


def test_tier_rejects_non_allowlisted():
    g = "https://news.google.com/rss/articles/x"
    assert _tier_for("BBC", g, PRIMARY, SECONDARY)[0] is None
    assert _tier_for("Upstox", g, PRIMARY, SECONDARY)[0] is None
    assert _tier_for("", g, PRIMARY, SECONDARY)[0] is None


def test_tier_fallback_to_link_domain():
    assert _tier_for("", "https://www.moneycontrol.com/news/x",
                     PRIMARY, SECONDARY)[0] == "primary"


def test_bullish_headlines_positive():
    r = news_agent.analyze([
        _h("Reliance beats estimates, profit surges to record high"),
        _h("Brokerage upgrade: strong growth outlook, dividend raised"),
    ])
    assert r["score"] > 0
    assert r["n"] == 2


def test_bearish_headlines_negative():
    r = news_agent.analyze([
        _h("SEBI probe: company faces fine, stock plunges on fraud fears"),
        _h("Downgrade after weak results, analysts warn of selloff"),
    ])
    assert r["score"] < 0


def test_empty_headlines_neutral():
    r = news_agent.analyze([])
    assert r["score"] == 0.0
    assert r["n"] == 0
    assert r["reasons"]


def test_primary_weighted_over_secondary():
    # same phrase, primary outlet should count more than secondary
    rp = news_agent.analyze([_h("profit surges to record", tier="primary")])
    rs = news_agent.analyze([_h("profit surges to record", tier="secondary",
                                source="Reuters")])
    assert rp["pos"] > rs["pos"]
