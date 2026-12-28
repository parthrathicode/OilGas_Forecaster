"""News cleaning, entity and event reading, and the trained headline model."""
import datetime as dt

import numpy as np
import pytest

from config import MAX_HEADLINE_CHARS
from news_feed import HALF_LIFE_HOURS, _safe_link, _tokens, cluster_stories, get_risk_gauge_data, remove_duplicates, time_weights
from nlp_entities import classify_event, find_entities
from nlp_scorer import CLASSES, clean_text, risk_level

NOW = dt.datetime(2026, 12, 28, 12, tzinfo=dt.timezone.utc)


def test_clean_text():
    assert clean_text("  Oil\x00 jumps \n 5% ") == "Oil jumps 5%"
    assert len(clean_text("x" * 1000)) == MAX_HEADLINE_CHARS and clean_text(None) == ""


def test_only_web_links_survive():
    assert _safe_link("javascript:alert(1)") == "" and _safe_link("https://example.com/a") == "https://example.com/a"


def test_duplicates_are_merged_and_counted():
    items = [{"title": t} for t in ("Oil jumps after Hormuz tanker attack", "Oil jumps after tanker attack in Hormuz", "OPEC+ agrees to raise output in January")]
    kept = remove_duplicates(items)
    assert [k["coverage"] for k in kept] == [2, 1]


def test_older_news_weighs_less():
    w = time_weights([NOW, NOW - dt.timedelta(hours=HALF_LIFE_HOURS), NOW - dt.timedelta(hours=2 * HALF_LIFE_HOURS), NOW + dt.timedelta(hours=5)], NOW)
    np.testing.assert_allclose(w, [1, 0.5, 0.25, 1])


def test_risk_bands():
    assert [get_risk_gauge_data(v)["level"] for v in (0.1, 0.3, 0.5, 0.7, 0.9)] == ["Minimal", "Low", "Moderate", "Elevated", "Critical"]
    assert risk_level(0.9) == "Critical"


def test_entities_and_events():
    found = {e["name"] for e in find_entities("Iran threatens to close the Strait of Hormuz as OPEC meets")}
    assert {"Iran", "Strait of Hormuz", "OPEC+"} <= found or {"Iran", "Strait of Hormuz", "OPEC"} <= found
    assert classify_event("Iran closes the Strait of Hormuz after new strikes")["event"] == "Chokepoint disruption"


@pytest.fixture(scope="module")
def scorer():
    from nlp_scorer import get_shared_scorer
    s = get_shared_scorer()
    if not s.engine_name.lower().startswith("finbert"):
        pytest.skip("FinBERT is not on this computer")
    return s


CASES = [("Iran closes the Strait of Hormuz after new strikes", "Bullish"), ("OPEC+ agrees to raise output by 500,000 barrels a day", "Bearish"),
         ("Refinery bombed in major escalation, crude exports halted", "Bullish"), ("Crude slides as US inventories build and demand fears grow", "Bearish")]


@pytest.mark.parametrize("text,direction", CASES)
def test_clear_headlines(scorer, text, direction):
    r = scorer.analyze_headline(text)
    assert r["direction"] == direction
    assert sum(r["direction_probabilities"].values()) == pytest.approx(1, abs=0.01)
    assert 0 <= r["risk_score"] <= 1 and set(r["direction_probabilities"]) == set(CLASSES) and r["reasoning"]


def test_tone_and_price_effect_differ(scorer):
    r = scorer.analyze_headline("Refinery bombed in major escalation, crude exports halted")
    assert r["sentiment"].lower() == "negative" and r["direction"] == "Bullish"


def test_word_explanations_cover_the_headline(scorer):
    text = "Tanker attacked near Hormuz"
    assert [w["word"] for w in scorer.explain_words(text)] == text.split()


def test_published_scores_are_reproduced(scorer, reports):
    """Scores the independent test headlines again with the shipped model."""
    lab = reports["nlp"]
    examples = lab["examples"]
    assert len(examples) == lab["independent"]["v4"]["n"]
    again = [r["direction"] for r in scorer.analyze_headlines([e["text"] for e in examples])]
    accuracy = np.mean([a == e["label"] for a, e in zip(again, examples)]) * 100
    assert accuracy == pytest.approx(lab["independent"]["v4"]["accuracy"], abs=1.2)
    matrix = np.array(lab["independent"]["v4"]["confusion"])
    assert matrix.sum() == len(examples) and np.trace(matrix) / matrix.sum() * 100 == pytest.approx(lab["independent"]["v4"]["accuracy"], abs=0.01)


def test_stories_group_related_headlines(scorer):
    titles = ["Iran closes Strait of Hormuz to tankers", "Tankers turn back as Iran shuts Strait of Hormuz", "Indian Oil opens new refinery in Gujarat"]
    items = [{**scorer.analyze_headline(t), "title": t, "coverage": 1, "weight": 1.0, "published": NOW, "tokens": _tokens(t)} for t in titles]
    embeddings, _ = scorer.finbert.encode(titles) if hasattr(scorer, "finbert") else (None, None)
    stories = cluster_stories(items, embeddings)
    assert sum(s["count"] for s in stories) == 3
