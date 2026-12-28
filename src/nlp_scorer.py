"""
News intelligence: tone, oil-price impact and geopolitical risk
================================================================
Each headline goes through four layers, kept separate because they answer different questions:

1. **Tone** - FinBERT (ProsusAI/finbert): does this read as good or bad financial news?
2. **Oil-price impact** - a logistic head trained on human-labelled oil headlines. It reads
   FinBERT's 768-number sentence embedding, its tone and the domain signals below. "Tanker
   attacked" is negative in tone but bullish for crude, which tone alone gets wrong.
3. **Domain signals** - supply-risk and easing vocabulary, plus reported price moves.
4. **Entities and events** - who and where, the event type and its severity (``nlp_entities``).

The risk score (0-1) combines event severity, supply signals and tone. If FinBERT is not
available the scorer falls back to the domain signals and says so.
"""

from __future__ import annotations

import os
import re
import threading
import warnings

import numpy as np

from config import ARTIFACT_DIR, MAX_HEADLINE_CHARS, get_logger
from nlp_entities import classify_event, find_entities

log = get_logger("nlp")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

# The global environment may contain a broken TensorFlow install; make sure
# transformers only ever looks at PyTorch.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_NAME = "ProsusAI/finbert"
CLASSES = ["Bearish", "Neutral", "Bullish"]

# --------------------------------------------------------------------------
# Domain lexicon
# --------------------------------------------------------------------------
SUPPLY_RISK = {
    "Conflict": r"\b(wars?|conflicts?|clash(es)?|fighting|invasion|invade[sd]?|military|troops|hostilit\w+)\b",
    "Attacks": r"\b(attack(s|ed)?|airstrikes?|strikes? on|drones?|missiles?|bomb(ing|ed|s)?|explosions?|sabotage)\b",
    "Sanctions": r"\b(sanction(s|ed)?|embargo(es)?|price cap|export ban|blacklist\w*)\b",
    "Chokepoints": r"\b(hormuz|red sea|suez|bab[- ]el[- ]mandeb|houthis?|strait|shipping lanes?)\b",
    "Closure": r"\b(clos(e|es|ed|ing|ure)|block(s|ed|ing)?) .{0,30}\b(strait|hormuz|canal|port|terminal|pipeline|waterway|route)s?\b",
    "Tensions": r"\b(tensions?|escalat\w*|threat(s|en\w*)?|crisis|unrest|turmoil|instability|retaliat\w*)\b",
    "Supply cuts": r"\b((output|production|supply) cuts?|cuts? (output|production|supply)|"
                   r"curb(s|ed|ing)? (output|production|supply)|extends? cuts?|deeper cuts?)\b",
    "Outages": r"\b(outages?|disruptions?|disrupt(s|ed|ing)?|shut(down|s|-in)?|halt(s|ed)?|"
               r"force majeure|hurricane|blockade|seiz(e|ed|ure))\b",
}

EASING = {
    "De-escalation": r"\b(ceasefire|truce|peace (deal|talks|treaty|agreement)|de-?escalat\w*|"
                     r"diplomac\w*|diplomatic (progress|breakthrough|talks)|"
                     r"eas(e|es|ed|ing) .{0,25}(worr\w+|fears?|concerns?|tensions?))\b",
    "More supply": r"\b((boost|raise|increase|hike|lift)(s|d|ed|ing)? (output|production|supply)|"
                   r"(rising|ample|abundant|growing|higher|excess|plentiful|strong|record) "
                   r"(supply|supplies|output|production)|supply (glut|overhang|outlook)|"
                   r"output (rise|hike|increase)s?|unwind\w* cuts?|"
                   r"(resum\w*|restart\w*|restor\w*) (oil |crude |gas )?(exports?|production|output|flows?|shipments?|loadings?)|reopen\w*)\b",
    "Weak demand": r"\b(recession|slowdown|weak(er|ening)? demand|demand (concerns?|fears?|worries|slump)|"
                   r"glut|oversuppl\w*|surplus|inventor(y|ies) (build|rise)s?|stockpiles? (rise|build)s?)\b",
}

PRICE_UP = r"\b(rise[sd]?|rising|surge[sd]?|surging|jump(s|ed)?|climb(s|ed)?|rall(y|ies|ied)|" \
           r"gain(s|ed)?|soar(s|ed|ing)?|spike[sd]?|higher|highs?|highest|rebound(s|ed)?)\b"
PRICE_DOWN = r"\b(fall(s|ing)?|fell|drop(s|ped)?|slump(s|ed)?|plunge[sd]?|plunging|tumble[sd]?|" \
             r"slide[sd]?|slip(s|ped)?|decline[sd]?|lower|lows?|lowest|sink(s)?|sank|crash(es|ed)?|" \
             r"retreat(s|ed)?|ease[sd]?|easing|weaker|loss(es)?|pressures?|weighs?)\b"

_SUPPLY_RE = {k: re.compile(v, re.I) for k, v in SUPPLY_RISK.items()}
_EASING_RE = {k: re.compile(v, re.I) for k, v in EASING.items()}
_UP_RE = re.compile(PRICE_UP, re.I)
_DOWN_RE = re.compile(PRICE_DOWN, re.I)

# Simple tone words used only when FinBERT is unavailable (offline, no cache).
_NEG_WORDS = re.compile(r"\b(war|attack|crisis|fears?|risk|threat|loss|slump|plunge|crash|sanction)\w*", re.I)
_POS_WORDS = re.compile(r"\b(gain|growth|record|deal|agree|recover|strong|boost|peace|stabil)\w*", re.I)


def risk_level(score: float) -> str:
    if score >= 0.75:
        return "Critical"
    if score >= 0.60:
        return "Elevated"
    if score >= 0.40:
        return "Moderate"
    if score >= 0.25:
        return "Low"
    return "Minimal"


def clean_text(text, max_chars: int = MAX_HEADLINE_CHARS) -> str:
    """Input validation: string, no control characters, single spaces, bounded length."""
    if not isinstance(text, str):
        return ""
    text = _CONTROL_CHARS.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


_shared_scorer = None
_shared_lock = threading.Lock()


def get_shared_scorer():
    """
    Process-wide FinBERT instance. Thread-safe, so the app can start loading
    the model in the background while market data downloads; later callers
    simply wait for (and reuse) the same instance.
    """
    global _shared_scorer
    with _shared_lock:
        if _shared_scorer is None:
            _shared_scorer = GeopoliticalRiskScorer()
        return _shared_scorer


def signals(text: str) -> dict:
    """Domain vocabulary found in a headline."""
    supply = [k for k, rx in _SUPPLY_RE.items() if rx.search(text)]
    easing = [k for k, rx in _EASING_RE.items() if rx.search(text)]
    # Strip matched driver phrases before counting price-move words, so
    # "rising supply" is read as more supply, not as rising prices.
    remainder = text
    for rx in list(_EASING_RE.values()) + list(_SUPPLY_RE.values()):
        remainder = rx.sub(" ", remainder)
    return {"supply": supply, "easing": easing,
            "up": len(_UP_RE.findall(remainder)), "down": len(_DOWN_RE.findall(remainder))}


def domain_features(sig: dict) -> np.ndarray:
    supply, easing = len(sig["supply"]), len(sig["easing"])
    return np.array([min(supply, 3), min(easing, 3), min(sig["up"], 2), min(sig["down"], 2),
                     np.sign(supply - easing + 2 * (sig["up"] - sig["down"]))], dtype=float)


def impact_inputs(embedding, tone, domain) -> np.ndarray:
    """Input vector of the impact head: FinBERT embedding, tone probabilities, domain signals."""
    return np.concatenate([embedding, tone, domain], axis=1)


def supply_prior(domain: np.ndarray) -> np.ndarray:
    """
    Direction implied by economics when a headline reports a supply or demand event but no price
    move: +1 for lost supply, -1 for easing. Labelled examples of real closures are almost
    non-existent, so this is stated as an explicit rule instead of being left to the classifier.
    """
    domain = np.atleast_2d(domain)
    quiet = (domain[:, 2] == 0) & (domain[:, 3] == 0)
    return np.where(quiet, np.sign(domain[:, 0] - domain[:, 1]), 0.0)


def impact_logits(head: dict, inputs: np.ndarray, domain: np.ndarray) -> np.ndarray:
    prior = supply_prior(domain)[:, None] * np.array([-1.0, 0.0, 1.0]) * float(head.get("prior", 0.0))
    return inputs @ head["coef"].T + head["intercept"] + prior


class FinBert:
    """FinBERT forward pass returning both the sentence embedding and the tone probabilities."""

    def __init__(self, model_name: str = MODEL_NAME):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.torch = torch
        try:        # cached weights first: faster, and works with no connection
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.order = [labels["positive"], labels["negative"], labels["neutral"]]

    def encode(self, texts: list[str], batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """(n x 768) embeddings and (n x 3) positive / negative / neutral probabilities."""
        order = np.argsort([len(t) for t in texts])          # similar lengths together: less padding
        embedding, tone = np.zeros((len(texts), 768), np.float32), np.zeros((len(texts), 3), np.float32)
        with self.torch.inference_mode():
            for start in range(0, len(order), batch):
                rows = order[start:start + batch]
                tokens = self.tokenizer([texts[i] for i in rows], return_tensors="pt", padding=True, truncation=True, max_length=96)
                pooled = self.model.bert(**tokens).pooler_output
                embedding[rows] = pooled.numpy()
                tone[rows] = self.model.classifier(pooled).softmax(-1).numpy()[:, self.order]
        return embedding, tone


class GeopoliticalRiskScorer:
    """Scores headlines for tone, oil-price impact and geopolitical risk."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.available, self.error, self.nlp_pipeline, self.head = False, None, None, None
        try:
            self.nlp_pipeline = FinBert(model_name)
            self.available = True
            log.info("FinBERT loaded (%s)", model_name)
        except Exception as exc:  # offline with no cached weights, etc.
            self.error = str(exc)
            log.warning("FinBERT unavailable (%s); using domain signals only", exc)
        path = ARTIFACT_DIR / "models" / "impact_head.npz"
        if self.available and path.exists():
            stored = np.load(path)
            self.head = {key: stored[key] for key in stored.files}

    @property
    def engine_name(self) -> str:
        if getattr(self, "head", None) is not None:
            return "FinBERT + trained impact head"
        return "FinBERT + domain signals" if self.available else "Domain signals (FinBERT offline)"

    # ------------------------------------------------------------------
    def _read(self, texts: list[str]) -> tuple[list[dict], list[dict | None]]:
        """(tone probabilities, impact probabilities or None) for each text."""
        if self.available:
            embedding, tone = self.nlp_pipeline.encode(texts)
            tones = [{"positive": float(p), "negative": float(n), "neutral": float(u)} for p, n, u in tone]
            if getattr(self, "head", None) is None:
                return tones, [None] * len(texts)
            domain = np.stack([domain_features(signals(t)) for t in texts])
            logits = impact_logits(self.head, impact_inputs(embedding, tone, domain), domain)
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            return tones, [dict(zip(CLASSES, map(float, row / row.sum()))) for row in e]
        tones = []
        for text in texts:
            neg, pos = len(_NEG_WORDS.findall(text)), len(_POS_WORDS.findall(text))
            total = neg + pos + 1
            tones.append({"negative": neg / total, "positive": pos / total, "neutral": 1 / total})
        return tones, [None] * len(texts)

    @staticmethod
    def _signals(text: str) -> dict:
        return signals(text)

    def _score(self, text: str, tone: dict, impact_probability: dict | None = None) -> dict:
        sig, event, entities = signals(text), classify_event(text), find_entities(text)
        pos, neg, neu = tone.get("positive", 0), tone.get("negative", 0), tone.get("neutral", 0)
        label = max(("positive", pos), ("negative", neg), ("neutral", neu), key=lambda p: p[1])

        # Risk intensity: what happened matters most, tone adjusts.
        tone_component = 0.5 + 0.5 * (neg - pos)
        domain_component = 0.30 + 0.20 * min(len(sig["supply"]), 3) - 0.12 * min(len(sig["easing"]), 2)
        risk = float(min(0.98, max(0.02, 0.25 * tone_component + 0.40 * domain_component + 0.35 * event["severity"])))

        if impact_probability is None:
            balance = domain_features(sig)[4]
            direction = CLASSES[int(balance) + 1]
            impact_confidence = None
        else:
            direction = max(impact_probability, key=impact_probability.get)
            impact_confidence = round(impact_probability[direction] * 100, 1)

        if sig["supply"] and direction != "Bearish":
            impact = "Supply risk"
        elif "De-escalation" in sig["easing"]:
            impact = "De-escalation"
        elif {"More supply", "Weak demand"} & set(sig["easing"]):
            impact = "Oversupply / weak demand"
        else:
            impact = {"Bullish": "Upward price pressure", "Bearish": "Downward price pressure"}.get(direction, "Limited market impact")

        return {
            "headline": text,
            "sentiment": label[0].capitalize(),
            "confidence": round(label[1] * 100, 1),
            "probabilities": {"positive": pos, "negative": neg, "neutral": neu},
            "risk_score": round(risk, 3),
            "risk_level": risk_level(risk),
            "severity": "high" if risk >= 0.6 else ("moderate" if risk >= 0.4 else "low"),
            "direction": direction,
            "direction_probabilities": impact_probability,
            "direction_confidence": impact_confidence,
            "impact": impact,
            "drivers": sig["supply"] + sig["easing"],
            "event": event["event"],
            "event_severity": event["severity"],
            "mechanism": event["mechanism"],
            "entities": entities,
            "reasoning": self._explain(direction, impact_confidence, sig, label, event, entities),
        }

    @staticmethod
    def _explain(direction, confidence, sig, label, event, entities) -> str:
        parts = []
        if event["events"]:
            parts.append(f"This reads as {event['event'].lower()}: {event['mechanism'][0].lower()}{event['mechanism'][1:]}.")
        places = [e["name"] for e in entities if e["kind"] != "organisation"]
        if places:
            parts.append(f"It concerns {', '.join(places[:3])}.")
        drivers = sig["supply"] + sig["easing"]
        if drivers:
            parts.append("Detected " + ", ".join(d.lower() for d in drivers) + " signals.")
        if sig["up"] or sig["down"]:
            moves = [word for word, count in (("rising", sig["up"]), ("falling", sig["down"])) if count]
            parts.append(f"The headline reports {' and '.join(moves)} prices.")
        parts.append(f"FinBERT reads the tone as {label[0]} ({label[1] * 100:.0f}% confidence).")
        verdict = {"Bullish": "supportive for crude", "Bearish": "a weight on crude"}.get(direction, "no clear direction for crude")
        parts.append(f"Net effect: {verdict}" + (f" ({confidence:.0f}% confidence)." if confidence else "."))
        return " ".join(parts)

    def explain_words(self, text: str) -> list[dict]:
        """
        Occlusion explanation: remove each word in turn and measure how much the predicted
        class loses. Positive values supported the prediction, negative values opposed it.
        """
        words = clean_text(text).split()[:40]
        if not words or getattr(self, "head", None) is None:
            return []
        variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) or "." for i in range(len(words))]
        _, probabilities = self._read(variants)
        direction = max(probabilities[0], key=probabilities[0].get)
        full = probabilities[0][direction]
        return [{"word": w, "effect": round(full - p[direction], 4)} for w, p in zip(words, probabilities[1:])]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze_headlines(self, headlines: list[str]) -> list[dict]:
        headlines = [t for t in (clean_text(h) for h in headlines) if t]
        if not headlines:
            return []
        return [self._score(text, tone, impact) for text, tone, impact in zip(headlines, *self._read(headlines))]

    def analyze_headline(self, headline: str) -> dict:
        return self.analyze_headlines([headline])[0]

    def get_risk_score(self, headline: str) -> float:
        return self.analyze_headline(headline)["risk_score"]

    def analyze_multiple(self, headlines: list[str]) -> dict:
        results = self.analyze_headlines(headlines)
        scores = [r["risk_score"] for r in results]
        aggregate = float(np.mean(scores)) if scores else 0.5
        return {
            "individual_results": results,
            "aggregate_risk_score": round(aggregate, 3),
            "risk_level": risk_level(aggregate),
            "total_headlines": len(results),
            "high_risk_count": sum(1 for r in results if r["severity"] == "high"),
            "bullish": sum(1 for r in results if r["direction"] == "Bullish"),
            "bearish": sum(1 for r in results if r["direction"] == "Bearish"),
            "neutral": sum(1 for r in results if r["direction"] == "Neutral"),
        }


if __name__ == "__main__":
    scorer = GeopoliticalRiskScorer()
    samples = [
        "OPEC+ agrees to extend production cuts into next year",
        "Oil prices surge as Houthi drone attacks disrupt Red Sea shipping",
        "Crude slides as US inventories build and demand fears grow",
        "Ceasefire talks progress, easing supply worries in the Middle East",
        "India announces plans to boost electric vehicle subsidies",
    ]
    for item in scorer.analyze_headlines(samples):
        print(f"{item['risk_score']:.2f}  {item['direction']:8s} {item['impact']:26s} {item['headline']}")
