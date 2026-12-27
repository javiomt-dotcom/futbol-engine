"""NBA: marcadores y calendario del scoreboard público de ESPN; ratings de ataque y defensa por equipo.

Igual que la NFL pero sólo con equipos: puntos = media + localía + ataque propio - defensa rival
+ cansancio por jugar en días seguidos (back-to-back), que también es del equipo. No entran jugadores.
Margen y total se tratan como normales alrededor de lo esperado.

Por ahora la NBA sólo alimenta el simulador de la app: no se registran picks en papel hasta que
backtest_nba.py elija los parámetros con las temporadas de desarrollo y los juzgue con las de prueba.
Mientras no exista backtest_nba.json se usan valores provisionales (PROVISIONAL).

El historial ya bajado vive en nba_history.json (en el repo), para que cada corrida sólo pida a ESPN los días nuevos.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from concurrent.futures import ThreadPoolExecutor

import requests

from fx import espn, ratings, sim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY = os.path.join(ROOT, "nba_history.json")
REPORT = os.path.join(ROOT, "backtest_nba.json")
FIRST_SEASON = 2020          # año en que empieza la temporada (octubre)
DAYS = 3
# Provisionales hasta correr backtest_nba.py: desviaciones típicas del margen y del total en la NBA.
PROVISIONAL = {"half_life": 90, "ridge": 5.0, "sd_margin": 12.5, "sd_total": 18.5}
YEARS = 2


def params() -> dict:
    """Los parámetros elegidos por backtest_nba.py, o los provisionales."""
    try:
        with open(REPORT, encoding="utf-8") as f:
            return {**PROVISIONAL, **json.load(f)["elegido"], "validated": True}
    except (OSError, KeyError, ValueError):
        return {**PROVISIONAL, "validated": False}


def _american(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if v == 0:
        return None
    return round(1 + v / 100 if v > 0 else 1 + 100 / -v, 3)


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def events(raw: dict, day: dt.date) -> list[dict]:
    """Partidos del día (fecha de EE.UU.). El marcador cuenta tiempos extra, como las apuestas de la NBA."""
    out = []
    for ev in raw.get("events", []):
        try:
            comp = ev["competitions"][0]
            side = {c["homeAway"]: c for c in comp["competitors"]}
            status = ev["status"]["type"]
            when = ev["date"]
        except (KeyError, IndexError, TypeError):
            continue
        done = bool(status.get("completed"))
        g = {"id": str(ev.get("id")), "date": day, "kickoff": when if when.endswith("Z") else None,
             "home": side["home"]["team"]["displayName"], "away": side["away"]["team"]["displayName"],
             "neutral": bool(comp.get("neutralSite")), "hs": None, "as": None}
        if done:
            hs, as_ = _num(side["home"].get("score")), _num(side["away"].get("score"))
            g["hs"], g["as"] = (int(hs), int(as_)) if hs is not None and as_ is not None else (None, None)
        odds = (comp.get("odds") or [{}])[0] if isinstance(comp.get("odds"), list) else {}
        if isinstance(odds, dict):
            g["spread"] = home_line(odds.get("details"), side["home"]["team"].get("abbreviation"), side["away"]["team"].get("abbreviation"))
            g["total"] = _num(odds.get("overUnder"))
            g["ml_h"] = _american((odds.get("homeTeamOdds") or {}).get("moneyLine"))
            g["ml_a"] = _american((odds.get("awayTeamOdds") or {}).get("moneyLine"))
        out.append(g)
    return out


def home_line(details, home: str | None, away: str | None) -> float | None:
    """Puntos por los que el local es favorito, desde el texto de ESPN ("BOS -5.5" o "EVEN"). Negativo si el favorito es la visita."""
    if not isinstance(details, str) or not details.strip():
        return None
    if details.strip().upper() in ("EVEN", "PK", "PICK"):
        return 0.0
    parts = details.split()
    if len(parts) != 2 or _num(parts[1]) is None:
        return None
    L = abs(_num(parts[1]))
    if parts[0] == home:
        return L
    if parts[0] == away:
        return -L
    return None


def _days(season: int) -> list[dt.date]:
    a, b = dt.date(season, 10, 1), dt.date(season + 1, 6, 30)
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


def _fetch(day: dt.date, session=None):
    try:
        return day, events(espn.scoreboard("basketball", "nba", day, session), day)
    except (requests.RequestException, ValueError, OSError, KeyError):
        return day, None


def load() -> dict:
    if not os.path.exists(HISTORY):
        return {"fetched": [], "games": []}
    with open(HISTORY, encoding="utf-8") as f:
        return json.load(f)


def with_rest(gs: list[dict]) -> list[dict]:
    """Marca a cada equipo que jugó el día anterior (back-to-back)."""
    played = {}
    for g in gs:
        played.setdefault(g["home"], set()).add(g["date"])
        played.setdefault(g["away"], set()).add(g["date"])
    for g in gs:
        tired = lambda t: 1.0 if g["date"] - dt.timedelta(days=1) in played.get(t, ()) else 0.0
        g["x_h"], g["x_a"] = {"b2b": tired(g["home"])}, {"b2b": tired(g["away"])}
        g["h_players"], g["a_players"] = [], []
    return gs


def update(today: dt.date, session=None) -> tuple[list[dict], list[dict]]:
    """Pide los días cerrados que faltan y los próximos DAYS días. Devuelve (jugados, por jugar)."""
    h = load()
    done = set(h["fetched"])
    closed = today - dt.timedelta(days=2)
    todo = [d for s in range(FIRST_SEASON, today.year + 1) for d in _days(s) if d <= closed and d.isoformat() not in done]
    ahead = [closed + dt.timedelta(days=i) for i in range(1, 3 + DAYS)]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda d: _fetch(d, session), todo + ahead))
    known = {g["id"] for g in h["games"]}
    live = []
    for day, evs in got:
        if evs is None:
            continue
        if day <= closed:
            h["fetched"].append(day.isoformat())
        for e in evs:
            if day <= closed and e["hs"] is not None and e["id"] not in known:
                h["games"].append({k: e[k] for k in ("id", "home", "away", "neutral", "hs", "as")} | {"date": day.isoformat()})
                known.add(e["id"])
            elif day > closed:
                live.append(e)
    h["games"].sort(key=lambda g: (g["date"], g["id"]))
    with open(HISTORY, "w", encoding="utf-8") as f:
        json.dump(h, f, ensure_ascii=False, separators=(",", ":"))
    hist = [{**g, "date": dt.date.fromisoformat(g["date"])} for g in h["games"]]
    hist += [e for e in live if e["hs"] is not None]
    return hist, [e for e in live if e["hs"] is None]


def fit(played: list[dict], asof: dt.date, half_life: float, ridge: float, years: int = YEARS) -> ratings.Ratings:
    """Sólo equipos. ridge_player=0 activa las covariables (back-to-back); no hay jugadores que encoger."""
    return ratings.fit(played, asof, half_life, years, ridge, ridge_player=0.0)


def odds_and_lines(g: dict) -> tuple[dict, dict]:
    """Momios y líneas con las claves de la app: spread positivo si el local es favorito por esos puntos (como la NFL)."""
    lines, odds = {}, {"ml:H": g.get("ml_h"), "ml:A": g.get("ml_a")}
    if g.get("spread") is not None:
        lines["spread"] = g["spread"]
    if g.get("total") is not None:
        lines["total"] = g["total"]
    return {k: v for k, v in odds.items() if v}, lines


def selections(today: dt.date, session=None) -> dict:
    p = params()
    played, upcoming = update(today, session)
    upcoming = [g for g in upcoming if today <= g["date"] <= today + dt.timedelta(days=DAYS)]
    allg = with_rest(sorted(played + upcoming, key=lambda g: g["date"]))
    r = fit([g for g in allg if g["hs"] is not None], today, p["half_life"], p["ridge"])
    games = []
    for g in upcoming:
        odds, lines = odds_and_lines(g)
        x = sim.points_game("nba", g["id"], "NBA", g["date"], g["kickoff"], g["home"], g["away"], g["home"], g["away"],
                            r, played, g, "normal", sd_m=p["sd_margin"], sd_t=p["sd_total"])
        # Cansancio: points_game usa sólo equipos; se suma el efecto de jugar en días seguidos.
        x["model"]["h"] = round(x["model"]["h"] + r._b("x:b2b") * g["x_h"]["b2b"], 3)
        x["model"]["a"] = round(x["model"]["a"] + r._b("x:b2b") * g["x_a"]["b2b"], 3)
        x["rest"] = {"home_b2b": bool(g["x_h"]["b2b"]), "away_b2b": bool(g["x_a"]["b2b"])}
        games.append({**x, "odds": odds, "lines": lines})
    out = {"matches": len(upcoming), "top": [], "mid": [], "sim": games,
           "status": "La NBA está sólo en el simulador mientras se valida con su backtest."}
    if not upcoming:
        out["status"] = "No hay partidos de NBA en los próximos días."
    return out
