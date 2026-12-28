"""
Entities and events in oil headlines
====================================
A transparent gazetteer: every country, organisation and chokepoint the platform recognises,
with the patterns that match it and its map position, plus an event taxonomy with a base
severity. Rules rather than a second neural network, so each label can be traced to the words
that triggered it.
"""

from __future__ import annotations

import re

# name -> (pattern, kind, longitude, latitude, map country name or None)
ENTITIES = {
    "United States": (r"\bU\.?S\.?A?\b(?!\w)|\bUnited States\b|\bAmerican?\b|\bWashington\b|\bWhite House\b|\bTrump\b", "country", -98, 39, "United States of America"),
    "Russia": (r"\bRussian?s?\b|\bMoscow\b|\bKremlin\b|\bPutin\b", "country", 90, 61, "Russia"),
    "Saudi Arabia": (r"\bSaudis?( Arabia)?\b|\bRiyadh\b", "country", 45, 24, "Saudi Arabia"),
    "Iran": (r"\bIran(ian)?s?\b|\bTehran\b", "country", 53, 32.5, "Iran"),
    "Iraq": (r"\bIraqi?s?\b|\bBaghdad\b|\bKurdistan\b", "country", 43.7, 33.2, "Iraq"),
    "Kuwait": (r"\bKuwaiti?\b", "country", 47.6, 29.3, "Kuwait"),
    "UAE": (r"\bU\.?A\.?E\.?\b|\bEmirat\w+\b|\bAbu Dhabi\b|\bDubai\b|\bFujairah\b", "country", 54, 24, "United Arab Emirates"),
    "Qatar": (r"\bQatari?\b|\bDoha\b", "country", 51.2, 25.3, "Qatar"),
    "Israel": (r"\bIsraeli?s?\b|\bTel Aviv\b|\bGaza\b|\bHamas\b", "country", 35, 31.5, "Israel"),
    "Yemen": (r"\bYemeni?\b|\bHouthis?\b", "country", 47.5, 15.5, "Yemen"),
    "Ukraine": (r"\bUkrain\w+\b|\bKyiv\b", "country", 31, 49, "Ukraine"),
    "Libya": (r"\bLibyan?\b", "country", 17, 27, "Libya"),
    "Nigeria": (r"\bNigerian?\b", "country", 8, 9.5, "Nigeria"),
    "Venezuela": (r"\bVenezuelan?\b|\bCaracas\b", "country", -66, 7, "Venezuela"),
    "Canada": (r"\bCanad(a|ian)\b|\bAlbertan?\b", "country", -110, 57, "Canada"),
    "Brazil": (r"\bBrazil(ian)?\b|\bPetrobras\b", "country", -52, -10, "Brazil"),
    "Norway": (r"\bNorw(ay|egian)\b", "country", 9, 61, "Norway"),
    "Kazakhstan": (r"\bKazakh\w*\b", "country", 67, 48, "Kazakhstan"),
    "China": (r"\bChin(a|ese)\b|\bBeijing\b", "country", 104, 35, "China"),
    "India": (r"\bIndian?s?\b|\bNew Delhi\b|\bDelhi\b|\bRBI\b|\brupee\b", "country", 79, 22, "India"),
    "Japan": (r"\bJapan(ese)?\b|\bTokyo\b", "country", 138, 37, "Japan"),
    "South Korea": (r"\bSouth Korean?\b|\bSeoul\b", "country", 128, 36, "South Korea"),
    "Turkey": (r"\bTurk(ey|ish|iye)\b|\bAnkara\b", "country", 35, 39, "Turkey"),
    "Egypt": (r"\bEgypt(ian)?\b|\bCairo\b", "country", 30, 27, "Egypt"),
    "European Union": (r"\bE\.?U\.?\b|\bEurop(e|ean)( Union)?\b|\bBrussels\b", "region", 10, 50, None),
    "Middle East": (r"\bMiddle East(ern)?\b|\bWest Asian?\b|\bPersian Gulf\b|\bGulf (states|producers|region|countries|exports?|oil)\b", "region", 48, 27, None),
    "Strait of Hormuz": (r"\bHormuz\b", "chokepoint", 56.4, 26.6, None),
    "Red Sea / Bab el-Mandeb": (r"\bRed Sea\b|\bBab[- ]el[- ]Mandeb\b", "chokepoint", 43.3, 12.6, None),
    "Suez Canal": (r"\bSuez\b", "chokepoint", 32.5, 30.2, None),
    "Strait of Malacca": (r"\bMalacca\b", "chokepoint", 101, 3, None),
    "OPEC+": (r"\bOPEC\b\+?|\boil cartel\b", "organisation", None, None, None),
    "IEA": (r"\bIEA\b|\bInternational Energy Agency\b", "organisation", None, None, None),
    "EIA": (r"\bEIA\b", "organisation", None, None, None),
    "Federal Reserve": (r"\bFed\b|\bFederal Reserve\b", "organisation", None, None, None),
    "Aramco": (r"\bAramco\b", "organisation", None, None, None),
    "Rosneft": (r"\bRosneft\b|\bLukoil\b", "organisation", None, None, None),
    "Indian refiners": (r"\bIOCL?\b|\bBPCL\b|\bHPCL\b|\bONGC\b|\bReliance\b|\bNayara\b|\bIndian (Oil|refiners?)\b", "organisation", None, None, None),
    "Oil majors": (r"\bExxon\w*\b|\bChevron\b|\bShell\b|\bBP\b|\bTotalEnergies\b", "organisation", None, None, None),
    "Banks and brokers": (r"\bGoldman( Sachs)?\b|\bJ\.?P\.? ?Morgan\b|\bMorgan Stanley\b|\bCiti(group)?\b|\bBofA\b|\bUBS\b", "organisation", None, None, None),
}

# event -> (pattern, base severity 0-1, plain-language mechanism)
EVENTS = {
    "Chokepoint disruption": (r"(hormuz|red sea|suez|bab[- ]el[- ]mandeb|strait|shipping (lane|route)s?|tankers?).*(attack|seiz|block|clos|disrupt|divert|rerout|halt|strike|struck|threat|mine)|(attack|seiz|block|clos|disrupt|strike).*(hormuz|red sea|suez|strait|tankers?)", 0.95, "Seaborne supply could be cut off or delayed"),
    "Military conflict": (r"\b(wars?|airstrikes?|air strikes?|missiles?|drones?|invasion|invade[sd]?|bomb\w*|troops|military|killed|fighting|clash\w*|attack\w*)\b", 0.80, "Fighting raises the risk premium on supply"),
    "Sanctions": (r"\b(sanction\w*|embargo\w*|price cap|export ban|blacklist\w*)\b", 0.65, "Restrictions reduce or reroute available barrels"),
    "Supply outage": (r"\b(outages?|force majeure|hurricane|wildfires?|explosions?|shut(s|down|-in)?\b|halt(s|ed)?|spill|protest\w*)", 0.65, "Production or transport is offline"),
    "OPEC+ policy": (r"\bOPEC\b.*\b(cut\w*|output|production|quota\w*|meet\w*|hike\w*|pause\w*|unwind\w*|supply)\b|\b(output|production) (cut|hike|quota|increase)s?\b", 0.50, "Producer policy changes planned supply"),
    "Diplomacy": (r"\b(ceasefire|truce|peace|talks|negotiat\w*|diplomac\w*|diplomatic|accord|nuclear deal)\b", 0.35, "Progress or failure moves the risk premium"),
    "Inventories": (r"\b(inventor(y|ies)|stockpiles?|stocks (rise|fall|build|draw)|crude draw|crude build|SPR|strategic (petroleum )?reserves?)\b", 0.30, "Stock changes reveal the supply-demand balance"),
    "Demand and economy": (r"\b(demand|recession|slowdown|growth|GDP|stimulus|economy|economic|Fed|interest rates?|tariffs?|trade war)\b", 0.40, "Economic activity sets how much oil is used"),
    "Fuel prices in India": (r"\b(petrol|diesel|fuel) (price|rate)s?\b|\bexcise\b|\bLPG\b", 0.20, "Domestic pricing, limited effect on world crude"),
    "Price move": (r"\b(oil|crude|brent|WTI)( prices?| futures)?\b.*\b(ris\w*|fall\w*|fell|jump\w*|surg\w*|slump\w*|drop\w*|climb\w*|gain\w*|plung\w*|slid\w*|rall\w*|stead\w*|eas\w*|slip\w*|soar\w*)\b", 0.30, "Reports a market move that has already happened"),
}
ESCALATORS = re.compile(r"\b(surge|soar|plunge|crash|collapse|critical|severe|massive|full|major|record|halts?|clos(e|ed|ure)|emergency|unprecedented|kill\w*)\b", re.I)
SOFTENERS = re.compile(r"\b(may|might|could|eas(e|es|ed|ing)|resum\w*|reopen\w*|recover\w*|avert\w*|unlikely|calm|limited|end(s|ed)?)\b", re.I)

_ENTITY_RE = {name: re.compile(spec[0], 0 if name in ("United States", "BP", "IEA", "EIA") else re.I) for name, spec in ENTITIES.items()}
_EVENT_RE = {name: re.compile(spec[0], re.I) for name, spec in EVENTS.items()}


def find_entities(text: str) -> list[dict]:
    found = []
    for name, pattern in _ENTITY_RE.items():
        match = pattern.search(text)
        if match:
            _, kind, lon, lat, country = ENTITIES[name]
            found.append({"name": name, "kind": kind, "matched": match.group(0), "lon": lon, "lat": lat, "country": country})
    return found


def classify_event(text: str) -> dict:
    """Highest-severity event type present, with severity adjusted by wording."""
    matches = [name for name, pattern in _EVENT_RE.items() if pattern.search(text)]
    if not matches:
        return {"event": "General market news", "events": [], "severity": 0.10, "mechanism": "No specific supply or demand event detected"}
    event = max(matches, key=lambda name: EVENTS[name][1])
    severity = EVENTS[event][1] + 0.05 * min(len(ESCALATORS.findall(text)), 2) - 0.12 * min(len(SOFTENERS.findall(text)), 2)
    return {"event": event, "events": matches, "severity": round(min(max(severity, 0.05), 1.0), 2), "mechanism": EVENTS[event][2]}
