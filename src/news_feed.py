"""
Live news feed
==============
Pulls oil and energy headlines from public Google News RSS searches (no API key), removes
near-duplicates, scores them, groups them into stories and builds a time-weighted risk index.
The last real fetch is stored, and offline mode replays it with its original timestamps.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import numpy as np
import requests

from config import HTTP_TIMEOUT_SECONDS, NEWS_LIMIT, SNAPSHOT_DIR, get_logger, is_offline
from nlp_scorer import risk_level

log = get_logger("news_feed")

RSS_FEEDS = [
    ("Oil prices & OPEC", "https://news.google.com/rss/search?q=oil+prices+OPEC+when:7d&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Crude oil markets", "https://news.google.com/rss/search?q=crude+oil+market+when:7d&hl=en-IN&gl=IN&ceid=IN:en"),
    ("India fuel & energy", "https://news.google.com/rss/search?q=india+crude+oil+petrol+diesel+when:7d&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Energy geopolitics", "https://news.google.com/rss/search?q=oil+supply+sanctions+OR+shipping+OR+conflict+when:7d&hl=en-IN&gl=IN&ceid=IN:en"),
]
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EnergyIntelligence/4.0"}
HALF_LIFE_HOURS = 36.0
DUPLICATE_SIMILARITY = 0.6
_STOPWORDS = set("a an and are as at be but by for from has have in into is it its of on or over says set than that the "
                 "their this to up was were what when will with after amid ahead oil crude price prices news today".split())


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def _parse_date(entry) -> dt.datetime:
    try:
        parsed = parsedate_to_datetime(entry.get("published") or entry.get("updated") or "")
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return dt.datetime.now(dt.timezone.utc)


def _safe_link(url: str) -> str:
    """Only http(s) links may reach the page (blocks javascript: and data: URLs)."""
    url = (url or "").strip()
    return url if urlparse(url).scheme in ("http", "https") else ""


def _fetch_feed(topic: str, url: str, timeout: float):
    """One RSS feed, retried once after a short pause on rate limits / server errors."""
    import feedparser

    for attempt in range(2):
        try:
            response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
            if response.status_code in (429, 500, 502, 503) and attempt == 0:
                time.sleep(1.0)
                continue
            response.raise_for_status()
            return feedparser.parse(response.content).entries
        except requests.RequestException as exc:
            if attempt == 1:
                log.warning("news feed '%s' failed: %s", topic, exc)
    return []


def _tokens(title: str) -> frozenset:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in _STOPWORDS and len(w) > 1)


def similarity(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def remove_duplicates(items: list[dict], threshold: float = DUPLICATE_SIMILARITY) -> list[dict]:
    """Drops headlines whose wording mostly repeats an earlier one and counts the copies as coverage."""
    kept: list[dict] = []
    for item in items:
        tokens = _tokens(item["title"])
        match = next((k for k in kept if similarity(tokens, k["tokens"]) >= threshold), None)
        if match:
            match["coverage"] += 1
        else:
            kept.append({**item, "tokens": tokens, "coverage": 1})
    return kept


def fetch_live_news(max_headlines: int = NEWS_LIMIT, timeout: float = HTTP_TIMEOUT_SECONDS) -> tuple[list[dict], bool]:
    """(headlines, live). Falls back to the last stored real fetch."""
    if not is_offline():
        with ThreadPoolExecutor(max_workers=len(RSS_FEEDS)) as pool:
            results = list(pool.map(lambda feed: (feed[0], _fetch_feed(feed[0], feed[1], timeout)), RSS_FEEDS))
        items = []
        for topic, entries in results:
            for entry in entries[:max_headlines]:
                title, source = (entry.get("title") or "").strip(), topic
                if " - " in title:      # Google News formats titles as "Headline - Publisher"
                    title, source = (part.strip() for part in title.rsplit(" - ", 1))
                    source = source.rsplit("|", 1)[-1].strip()
                if len(title) > 15:
                    items.append({"title": title, "source": source, "topic": topic, "link": _safe_link(entry.get("link", "")),
                                  "published": _parse_date(entry)})
        if items:
            items.sort(key=lambda h: h["published"], reverse=True)
            unique = remove_duplicates(items)[:max_headlines]
            for item in unique:
                item.pop("tokens")
            store = [{**i, "published": i["published"].isoformat()} for i in unique]
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            (SNAPSHOT_DIR / "news.json").write_text(json.dumps({"saved_at": dt.datetime.now(dt.timezone.utc).isoformat(), "items": store},
                                                               indent=1, ensure_ascii=False), encoding="utf-8")
            log.info("news: %d unique headlines from %d fetched", len(unique), len(items))
            return unique, True
        log.warning("all news feeds failed; using the last stored headlines")
    path = SNAPSHOT_DIR / "news.json"
    if not path.exists():
        return [], False
    stored = json.loads(path.read_text(encoding="utf-8"))["items"][:max_headlines]
    return [{**i, "published": dt.datetime.fromisoformat(i["published"])} for i in stored], False


# ---------------------------------------------------------------------------
# Scoring and aggregation
# ---------------------------------------------------------------------------
def time_weights(published: list[dt.datetime], now: dt.datetime, half_life: float = HALF_LIFE_HOURS) -> np.ndarray:
    """A headline loses half its weight every ``half_life`` hours."""
    hours = np.array([max((now - p).total_seconds() / 3600, 0) for p in published])
    return 0.5 ** (hours / half_life)


def cluster_stories(items: list[dict], embeddings: np.ndarray | None, threshold: float = 0.45) -> list[dict]:
    """Groups headlines about the same story by mean-centred FinBERT similarity plus shared words."""
    if not items:
        return []
    n, tokens = len(items), [_tokens(i["title"]) for i in items]
    words = np.array([[similarity(a, b) for b in tokens] for a in tokens])
    if embeddings is not None and n > 3:
        from sklearn.cluster import AgglomerativeClustering

        centred = embeddings - embeddings.mean(axis=0)
        centred /= np.linalg.norm(centred, axis=1, keepdims=True) + 1e-9
        shared = np.array([[len({e["name"] for e in a["entities"]} & {e["name"] for e in b["entities"]}) > 0 and a["event"] == b["event"]
                            for b in items] for a in items])
        score = 0.35 * (centred @ centred.T) + 0.65 * np.minimum(words * 2.5, 1) + 0.25 * shared
        distance = np.clip(1 - score, 0, 2)
        distance = (distance + distance.T) / 2
        np.fill_diagonal(distance, 0)
        labels = AgglomerativeClustering(n_clusters=None, distance_threshold=1 - threshold + 0.15, metric="precomputed",
                                         linkage="average").fit_predict(distance)
    else:
        labels = np.arange(n)
    stories = []
    for label in np.unique(labels):
        members = [items[i] for i in np.flatnonzero(labels == label)]
        lead = max(members, key=lambda m: (m["coverage"], m["weight"]))
        names: dict[str, int] = {}
        for m in members:
            for e in m["entities"]:
                names[e["name"]] = names.get(e["name"], 0) + 1
        stories.append({"headline": lead["title"], "event": lead["event"], "count": sum(m["coverage"] for m in members),
                        "articles": len(members), "risk": float(np.mean([m["risk_score"] for m in members])),
                        "direction": max(("Bullish", "Bearish", "Neutral"), key=[m["direction"] for m in members].count),
                        "entities": sorted(names, key=names.get, reverse=True)[:4],
                        "ids": [int(i) for i in np.flatnonzero(labels == label)]})
    return sorted(stories, key=lambda s: (-s["count"], -s["risk"]))


def score_news_feed(nlp_scorer, max_headlines: int = NEWS_LIMIT) -> dict:
    """Fetches the latest headlines, scores them in one batch and aggregates the result."""
    items, live = fetch_live_news(max_headlines=max_headlines)
    results = nlp_scorer.analyze_headlines([i["title"] for i in items])
    # Offline, ages are measured from the newest stored headline so the replay keeps its original weighting.
    now = dt.datetime.now(dt.timezone.utc) if live or not items else max(i["published"] for i in items)
    weights = time_weights([i["published"] for i in items], now)
    scored = [{**i, "coverage": i.get("coverage", 1), "weight": float(w), **{k: v for k, v in r.items() if k != "headline"}}
              for i, r, w in zip(items, results, weights)]

    embeddings = None
    if scored and getattr(nlp_scorer, "available", False):
        embeddings, _ = nlp_scorer.nlp_pipeline.encode([i["title"] for i in scored])
    stories = cluster_stories(scored, embeddings)
    scores = np.array([i["risk_score"] for i in scored])
    risk = float(np.average(scores, weights=weights)) if len(scores) and weights.sum() > 0 else 0.5

    def tally(values):
        out: dict[str, int] = {}
        for value in values:
            out[value] = out.get(value, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))

    places: dict[str, dict] = {}
    for item in scored:
        for e in item["entities"]:
            place = places.setdefault(e["name"], {**{k: e[k] for k in ("name", "kind", "lon", "lat", "country")}, "count": 0, "risk": [], "net": 0, "headlines": []})
            place["count"] += 1
            place["risk"].append(item["risk_score"])
            place["net"] += {"Bullish": 1, "Bearish": -1}.get(item["direction"], 0)
            place["headlines"].append(item["title"])
    for place in places.values():
        place["risk"], place["headlines"] = float(np.mean(place["risk"])), place["headlines"][:4]

    direction = {k: sum(1 for i in scored if i["direction"] == k) for k in ("Bullish", "Bearish", "Neutral")}
    return {
        "headlines": scored, "stories": stories, "places": sorted(places.values(), key=lambda p: -p["count"]),
        "aggregate_risk": round(risk, 3), "risk_level": risk_level(risk), "unweighted_risk": round(float(scores.mean()), 3) if len(scores) else 0.5,
        "high_risk_count": int((scores >= 0.6).sum()) if len(scores) else 0, "total_analyzed": len(scored),
        "bullish": direction["Bullish"], "bearish": direction["Bearish"], "neutral": direction["Neutral"],
        "tone": tally(i["sentiment"] for i in scored), "events": tally(i["event"] for i in scored),
        "drivers": tally(d for i in scored for d in i["drivers"]), "sources": tally(i["source"] for i in scored),
        "half_life_hours": HALF_LIFE_HOURS, "live": live, "engine": nlp_scorer.engine_name,
        "newest": max((i["published"] for i in scored), default=None), "timestamp": dt.datetime.now(),
    }


RISK_BANDS = [
    (0.75, "Critical", "Several severe supply threats in the news flow."),
    (0.60, "Elevated", "Geopolitical tension is building and may add a risk premium."),
    (0.40, "Moderate", "Mixed signals, no dominant supply shock."),
    (0.25, "Low", "News flow is calm or easing."),
    (0.00, "Minimal", "Very calm news environment."),
]


def get_risk_gauge_data(aggregate_risk: float) -> dict:
    for threshold, level, description in RISK_BANDS:
        if aggregate_risk >= threshold:
            return {"level": level, "description": description}
    return {"level": "Minimal", "description": RISK_BANDS[-1][2]}
