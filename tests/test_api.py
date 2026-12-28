"""The running application, offline: every endpoint, bad input, the analyst and the page bundle."""
import math
import re
import time

import pytest

from config import ROOT

GET = ["overview", "candles/wti", "candles/brent", "context", "forecast/short", "forecast/long", "news", "map", "india", "scenario/config",
       "lab/short", "lab/long", "lab/nlp", "lab/accuracy", "lab/data", "status"]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from server import app
    with TestClient(app) as c:
        end = time.time() + 90
        while time.time() < end:
            s = c.get("/api/status").json()
            if s.get("news_ready"):
                break
            assert not s.get("error"), s["error"]
            time.sleep(0.3)
        assert s["ready"] and s["news_ready"], s
        yield c


def walk(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from walk(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value[:400]):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, value


@pytest.mark.parametrize("path", GET)
def test_every_endpoint_answers_with_finite_numbers(client, path):
    r = client.get(f"/api/{path}")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    for where, v in walk(r.json()):
        assert not (isinstance(v, float) and not math.isfinite(v)), where


def test_offline_is_declared(client):
    s = client.get("/api/status").json()
    assert s["offline"] is True and s["live"] is False
    assert client.get("/api/news").json()["live"] is False


def test_pages_agree_with_each_other(client):
    """The same quantity must read the same everywhere it is shown."""
    o, f, l = (client.get(f"/api/{p}").json() for p in ("overview", "forecast/short", "forecast/long"))
    c, i = (client.get(f"/api/{p}").json() for p in ("scenario/config", "india"))
    assert o["spot"] == f["spot"] == l["spot"]
    assert o["forecast"]["day30"] == pytest.approx(f["quantiles"][3][-1], abs=0.01)
    assert o["forecast"]["lo80"] == pytest.approx(f["quantiles"][1][-1], abs=0.01)
    r = client.post("/api/scenario", json=c["default"]).json()
    assert r["baseline"]["wti"] == pytest.approx(o["forecast"]["day30"], abs=0.02)
    assert all(abs(v) < 0.01 for v in r["change_pct"].values())
    assert o["linked"]["petrol"] == pytest.approx(i["linked"]["estimated_petrol_inr"], abs=0.01)
    assert f["history"]["price"][-1] == f["spot"] and f["dates"][0] > f["history"]["date"][-1]


def test_forecast_shape(client):
    f = client.get("/api/forecast/short").json()
    assert len(f["dates"]) == 30 and all(len(q) == 30 for q in f["quantiles"])
    for day in range(30):
        column = [q[day] for q in f["quantiles"]]
        assert column == sorted(column)
    assert f["probability"]["up"] + 0 <= 100 and f["probability"]["up10"] < f["probability"]["up"]
    wide, narrow = (client.get(f"/api/forecast/short?risk={r}").json() for r in (0.95, 0.05))
    assert wide["quantiles"][5][-1] > narrow["quantiles"][5][-1]


def test_drawn_paths_end_on_the_forecast(client):
    """The jagged line is an illustration: it must start at today's price, stay in the range and end on the median."""
    get = lambda path: client.get(f"/api/{path}").json()  # noqa: E731
    short, long, india, base = get("forecast/short"), get("forecast/long"), get("india"), get("overview")
    q = short["quantiles"]
    routes = [(short["projected"], q[3], q[1], q[5]), (long["path"], long["price"], long["q10"], long["q90"]),
              *((india["outlook"]["projected"][f], *([row[i] for row in india["outlook"][f]] for i in (1, 0, 2))) for f in ("petrol", "diesel"))]
    for path, median, low, high in routes:
        assert path[-1] == pytest.approx(median[-1], abs=0.02) and len(path) == len(median)
        assert all(a - 0.02 <= p <= b + 0.02 for p, a, b in zip(path, low, high))
        turns = sum((b - a) * (c - b) < 0 for a, b, c in zip(path, path[1:], path[2:]))
        assert turns >= len(path) / 4, "the path should rise and fall like a market"
    assert base["path"]["projected"] == pytest.approx(short["projected"], abs=0.02)
    scenario = client.post("/api/scenario", json={"disruption": 3}).json()
    assert scenario["projected"][-1] == pytest.approx(scenario["median"][-1], abs=0.02)
    assert scenario["baseline_projected"][-1] == pytest.approx(scenario["baseline_path"][-1], abs=0.02)
    assert all(a > b for a, b in zip(scenario["projected"], scenario["baseline_projected"])), "a supply loss must lift the whole path"
    for c in get("lab/short")["crises"]:
        assert c["projected"][-1] == pytest.approx(c["v4"][-1], abs=0.02)


def test_past_predictions_are_the_stored_test_forecasts(client, reports):
    history, stored = client.get("/api/forecast/short").json()["history"], reports["short_term"]["series"]["1"]
    published = dict(zip(stored["date"], stored["v4"]))
    seen = [(p, published[d]) for d, p in zip(history["date"], history["predicted"]) if d in published]
    assert len(seen) > 400 and all(a == pytest.approx(b, abs=0.002) for a, b in seen)


def test_presets_move_the_right_way(client):
    presets = {p["key"]: p for p in client.get("/api/scenario/config").json()["comparison"]}
    assert presets["hormuz"]["change_pct"]["wti"] > presets["conflict"]["change_pct"]["wti"] > 0 > presets["recession"]["change_pct"]["wti"]
    assert presets["rupee"]["change_pct"]["wti"] == pytest.approx(0, abs=0.01) and presets["rupee"]["change_pct"]["petrol"] > 0


@pytest.mark.parametrize("method,path,body,code", [
    ("get", "nothing", None, 404), ("get", "candles/gold", None, 404), ("get", "lab/secret", None, 404), ("get", "forecast/short?risk=7", None, 422),
    ("post", "news/analyze", {"text": "oil"}, 422), ("post", "news/analyze", {"text": "x" * 5000}, 422), ("post", "scenario", {"bogus": 1}, 422),
    ("post", "scenario", {"supply": "many"}, 422), ("post", "chat", {"message": ""}, 422), ("post", "chat", {"message": "x" * 501}, 422),
])
def test_bad_requests_are_refused(client, method, path, body, code):
    r = client.get(f"/api/{path}") if method == "get" else client.post(f"/api/{path}", json=body)
    assert r.status_code == code and r.json()["detail"]


def test_other_hosts_are_refused(client):
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 400


QUESTIONS = [("hello", "greeting"), ("What is the price of oil now?", "price"), ("Where will crude be in 30 days?", "prediction"), ("Will oil hit $100?", "prediction"),
             ("What if Hormuz closes?", "scenario"), ("What if OPEC cuts 2 mb/d?", "scenario"), ("Why does petrol cost so much?", "india"), ("How accurate are the forecasts?", "accuracy"),
             ("What improved over the previous version?", "improvement"), ("Give me the 3 year outlook", "longterm"), ("Summarise the latest news", "news"), ("How does FinBERT work?", "finbert"),
             ("What are the limitations?", "limitations"), ("Who supplies India's crude?", "suppliers"), ("What does RMSE mean?", "metric"), ("Where does the data come from?", "data"),
             ("How volatile will oil be?", "volatility"), ("Tanker attacked near the Strait of Hormuz, crew evacuated", "headline")]


@pytest.mark.parametrize("question,topic", QUESTIONS)
def test_analyst_answers(client, question, topic):
    r = client.post("/api/chat", json={"message": question}).json()
    assert r["topic"] == topic, r["markdown"][:200]
    assert len(r["markdown"]) > 30 and r["engine"] and "nan" not in r["markdown"].lower().split()
    if r["chart"]:
        assert r["chart"]["x"] and r["chart"]["title"]


def test_analyst_quotes_the_platform(client):
    o = client.get("/api/overview").json()
    assert f"{o['spot']:.2f}" in client.post("/api/chat", json={"message": "What is the price of oil now?"}).json()["markdown"]
    follow = client.post("/api/chat", json={"message": "and in 7 days?", "history": [{"role": "user", "message": "Where will crude be in 30 days?"},
                                                                                     {"role": "assistant", "message": "...", "topic": "prediction"}]}).json()
    assert follow["topic"] == "prediction" and "7" in follow["markdown"]


def test_target_probability_falls_with_distance(client):
    def chance(level):
        text = client.post("/api/chat", json={"message": f"Will oil hit ${level}?"}).json()["markdown"]
        return float(re.search(r"(\d+(?:\.\d+)?)%", text).group(1))
    assert chance(85) > chance(95) > chance(110)


def test_page_bundle(client):
    dist = ROOT / "frontend" / "dist"
    page = client.get("/dashboard")
    assert page.status_code == 200 and "GeoCognitive" in page.text and "default-src 'self'" in page.headers["content-security-policy"]
    assets = re.findall(r'(?:src|href)="(/[^"]+)"', page.text)
    assert assets and all(client.get(a).status_code == 200 for a in assets)
    code = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in dist.glob("assets/*.js"))
    assert not re.search(r"AIza[0-9A-Za-z_-]{30}", code)     # no API key in the bundle
    assert client.get("/..%2f..%2fsrc%2fconfig.py").text == page.text or client.get("/..%2f..%2fsrc%2fconfig.py").status_code == 404
