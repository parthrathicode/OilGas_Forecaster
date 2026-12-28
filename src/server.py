"""
Web server
==========
FastAPI application: a small JSON API over ``service.Platform`` plus the built interface.

    python src/server.py [--port 8600] [--offline] [--no-browser]

It listens on this computer only (127.0.0.1) and starts answering before the models have loaded;
the interface shows the loading stages reported by ``/api/status``.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from config import MAX_CHAT_CHARS, MAX_HEADLINE_CHARS, ROOT, get_logger, is_offline, set_offline

log = get_logger("server")
DIST = ROOT / "frontend" / "dist"
_state: dict = {"platform": None, "analyst": None, "error": ""}


# ---------------------------------------------------------------------------
# Start-up
# ---------------------------------------------------------------------------
def start_platform() -> None:
    """Imports the scientific stack and boots the platform off the main thread."""
    try:
        from chatbot import MarketAnalyst
        from service import platform

        _state.update(platform=platform, analyst=MarketAnalyst(platform))
        platform.boot()
    except Exception as exc:
        log.exception("the platform could not start")
        _state["error"] = str(exc)[:300]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if _state["platform"] is None:
        threading.Thread(target=start_platform, daemon=True).start()
    yield


app = FastAPI(title="GeoCognitive API", version="4.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1200, compresslevel=5)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def headers(request: Request, call_next):
    begun = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        elapsed = (time.perf_counter() - begun) * 1000
        if elapsed > 1500:
            log.info("%s %s took %.0f ms", request.method, path, elapsed)
    elif path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    else:
        response.headers["Cache-Control"] = "no-cache"
    if not path.startswith("/api/docs"):
        response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                                                       "font-src 'self' data:; connect-src 'self'; frame-ancestors 'self'; base-uri 'self'; form-action 'self'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    log.exception("%s %s failed", request.method, request.url.path)
    return JSONResponse({"detail": "Something went wrong while preparing this data. The server log has the details."}, status_code=500)


def platform(need: str = "forecast"):
    p = _state["platform"]
    if p is None or not p.ready:
        raise HTTPException(503, _state["error"] or "The models are still loading.")
    if need == "news" and p.news is None:
        raise HTTPException(503, "The news models are still loading.")
    if need == "nlp" and p.nlp is None:
        raise HTTPException(503, "The language model is still loading.")
    return p


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
class Headline(BaseModel):
    text: str = Field(min_length=8, max_length=MAX_HEADLINE_CHARS)


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    message: str = Field(max_length=6000)
    topic: str | None = Field(default=None, max_length=40)


class Question(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_CHAT_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=12)


class ScenarioInput(BaseModel):
    """Every field is optional; the engine clips each one to its allowed range."""
    model_config = ConfigDict(extra="forbid")
    supply: float | None = None
    opec: float | None = None
    disruption: float | None = None
    demand: float | None = None
    slowdown: float | None = None
    risk: float | None = None
    volatility: float | None = None
    fx: float | None = None
    elasticity: float | None = None
    offset: float | None = None
    compliance: float | None = None
    income_elasticity: float | None = None
    speed: float | None = None


class Mode(BaseModel):
    offline: bool


@app.get("/api/status")
def status():
    p = _state["platform"]
    if p is None:
        return {"ready": False, "news_ready": False, "offline": is_offline(), "error": _state["error"],
                "stages": [{"key": "import", "label": "Scientific libraries", "state": "failed" if _state["error"] else "running", "detail": "", "seconds": None}]}
    return p.status()


@app.get("/api/overview")
def overview():
    p = platform()
    return p.cached("overview", p.overview)


@app.get("/api/candles/{symbol}")
def candles(symbol: str):
    p = platform()
    if symbol not in ("wti", "brent"):
        raise HTTPException(404, "Unknown symbol. Use wti or brent.")
    return p.cached(f"candles:{symbol}", lambda: p.candles(symbol))


@app.get("/api/context")
def context():
    p = platform()
    return p.cached("context", p.market_context)


@app.get("/api/forecast/short")
def forecast_short(risk: float | None = None):
    if risk is not None and not 0 <= risk <= 1:
        raise HTTPException(422, "risk must be between 0 and 1")
    p = platform()
    return p.cached(f"short:{risk}", lambda: p.short_term(risk))


@app.get("/api/forecast/long")
def forecast_long():
    p = platform()
    return p.cached("long", p.long_term)


@app.get("/api/news")
def news():
    p = platform("news")
    return p.cached("news", p.news_payload)


@app.post("/api/news/analyze")
def analyze(body: Headline):
    return platform("nlp").analyze(body.text)


@app.get("/api/lab/{name}")
def lab(name: str):
    p = platform()
    if name == "data":
        return p.cached("data", p.dataset_report)
    try:
        return p.cached("short_lab", p.short_lab) if name == "short" else p.lab({"long": "long_term"}.get(name, name))
    except KeyError:
        raise HTTPException(404, "Unknown report. Use short, long, nlp, accuracy or data.") from None


@app.get("/api/map")
def world_map():
    p = platform()
    return p.cached("map", p.world_map)


@app.get("/api/india")
def india():
    p = platform()
    return p.cached("india", p.india_payload)


@app.get("/api/scenario/config")
def scenario_config():
    p = platform()
    return p.cached("scenario", p.scenario_config)


@app.post("/api/scenario")
def scenario(body: ScenarioInput):
    try:
        return platform().scenario(body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@app.post("/api/chat")
def chat(body: Question):
    platform()
    return _state["analyst"].respond(body.message, [t.model_dump() for t in body.history])


@app.post("/api/mode")
def mode(body: Mode):
    p = platform("news")
    p.set_mode(body.offline)
    return p.status()


@app.post("/api/refresh")
def refresh():
    p = platform("news")
    if is_offline():
        raise HTTPException(409, "Offline mode is on. Switch to live data to refresh.")
    p.refresh_market()
    p.refresh_news()
    return p.status()


@app.api_route("/api/{rest:path}", methods=["GET", "POST"], include_in_schema=False)
def unknown(rest: str):
    raise HTTPException(404, "No such endpoint.")


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
if (DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def interface(path: str):
    """Static files where they exist, otherwise the single-page app."""
    target = (DIST / path).resolve()
    if path and target.is_file() and target.is_relative_to(DIST.resolve()):
        return FileResponse(target)
    index = DIST / "index.html"
    if not index.exists():
        raise HTTPException(503, "The interface has not been built. Run: npm install && npm run build in the frontend folder.")
    return FileResponse(index)


# ---------------------------------------------------------------------------
def free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit(f"No free port between {preferred} and {preferred + 19}.")


def open_when_ready(url: str, port: int) -> None:
    for _ in range(120):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                webbrowser.open(url)
                return
        time.sleep(0.25)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="GeoCognitive energy intelligence platform")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8600)))
    parser.add_argument("--offline", action="store_true", help="use the stored real data only")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    parser.add_argument("--strict-port", action="store_true", help="fail instead of moving to the next free port")
    args = parser.parse_args()
    if args.offline:
        set_offline(True)
    port = args.port if args.strict_port else free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"\n  GeoCognitive is starting at {url}\n  Close this window or press Ctrl+C to stop it.\n", flush=True)
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url, port), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
