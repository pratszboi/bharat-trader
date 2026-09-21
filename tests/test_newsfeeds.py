"""Tests for general-feed helpers: keyword filter + dedup (no network)."""
from src.data import news


def _h(title, source="livemint", feed="livemint-markets"):
    return {"title": title, "source": source, "link": "",
            "published": "", "tier": "primary", "feed": feed}


def test_filter_matches_company():
    heads = [
        _h("Infosys Q2 results beat estimates, raises guidance"),
        _h("AMD joins $1 trillion club as shares surge"),
        _h("RIL AGM: Reliance announces new energy push"),
    ]
    out = news.filter_by_keywords(heads, ["infosys"])
    assert len(out) == 1 and "Infosys" in out[0]["title"]
    out = news.filter_by_keywords(heads, ["reliance", "ril"])
    assert len(out) == 1 and "RIL" in out[0]["title"]


def test_filter_whole_word_no_false_positive():
    heads = [_h("Critical minerals policy announced by government")]
    # "itc" must NOT match "critical"
    assert news.filter_by_keywords(heads, ["itc"]) == []
    # but a real ITC headline matches
    heads2 = [_h("ITC hotels demerger gets shareholder nod")]
    assert len(news.filter_by_keywords(heads2, ["itc"])) == 1


def test_filter_multiword_keyword():
    heads = [_h("HDFC Bank Q2 profit rises 10%")]
    assert len(news.filter_by_keywords(heads, ["hdfc bank"])) == 1
    assert news.filter_by_keywords(heads, ["hdfc life"]) == []


def test_filter_empty_keywords():
    assert news.filter_by_keywords([_h("Anything")], []) == []


def test_dedup_removes_normalized_duplicates():
    a = _h("Infosys Q2 results beat estimates!", source="Moneycontrol")
    b = _h("infosys  q2 results beat estimates", source="")
    out = news.dedup([a, b])
    assert len(out) == 1
    assert out[0]["source"] == "Moneycontrol"  # publisher kept


def test_dedup_prefers_publisher():
    a = _h("Tata Steel falls on weak China data", source="")
    b = _h("Tata Steel falls on weak China data!", source="livemint")
    out = news.dedup([a, b])
    assert len(out) == 1
    assert out[0]["source"] == "livemint"


def test_dedup_keeps_distinct():
    heads = [_h("Infosys rises"), _h("TCS falls")]
    assert len(news.dedup(heads)) == 2


def test_dedup_never_raises():
    assert news.dedup(None) == []
    assert news.dedup([{}]) == []


def test_fetch_general_feeds_failure_safe(monkeypatch):
    # A dead feed must never break the run; per-feed failure goes to health.
    import requests
    from src.data import health as healthmod

    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(news.requests, "get", boom)
    h = healthmod.HealthTracker()
    out = news.fetch_general_feeds(h)
    assert out == []
    s = h.summary().get("news_livemint_markets", {})
    assert s.get("failed", 0) >= 1
