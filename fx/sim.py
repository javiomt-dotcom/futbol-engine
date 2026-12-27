"""Parámetros por equipo para que la app simule cada partido miles de veces.

Sólo se usa el comportamiento de los equipos: ataque, defensa, localía y forma reciente (el peso de cada
partido decae con el tiempo). No entran quarterbacks, pitchers abridores ni otros jugadores.

Cada partido se manda a la app con lo mínimo para simularlo:
- "goals" (fútbol y Champions): goles esperados de cada lado y la corrección de Dixon-Coles (rho).
- "normal" (NFL): puntos esperados de cada lado; margen y total normales con su desviación del backtest.
- "nb" (MLB): carreras esperadas de cada lado, binomial negativa con dispersión k.
Además, el perfil de cada equipo (índices de ataque y defensa, últimos resultados) y los momios que haya.
"""
from __future__ import annotations

import datetime as dt

FORM = 5        # últimos resultados que se muestran
RECENT = 10     # partidos para los promedios de anotados y recibidos


def _recent(played: list[dict], team: str, asof: dt.date, hk: str, ak: str) -> dict:
    """Últimos partidos del equipo antes de `asof`: forma (G, E, P, del más viejo al más nuevo) y promedios."""
    gs = sorted((g for g in played if g["date"] < asof and g.get(hk) is not None and team in (g["home"], g["away"])),
                key=lambda g: g["date"])[-RECENT:]
    form, gf, ga = [], [], []
    for g in gs:
        mine, theirs = (g[hk], g[ak]) if g["home"] == team else (g[ak], g[hk])
        gf.append(mine)
        ga.append(theirs)
        form.append("G" if mine > theirs else "E" if mine == theirs else "P")
    n = len(gs)
    return {"form": "".join(form[-FORM:]), "n": n, "gf": round(sum(gf) / n, 2) if n else None,
            "ga": round(sum(ga) / n, 2) if n else None}


def goals_team(mdl, team: str) -> dict:
    """Ataque y defensa del modelo de goles como múltiplos del promedio: 1.20 anota 20% más; 0.80 recibe 20% menos."""
    i = mdl.idx.get(team)
    return {"att": 1.0 if i is None else round(float(mdl.att[i]), 3),
            "def": 1.0 if i is None else round(float(mdl.dfn[i]), 3), "known": i is not None}


def ratings_team(r, team: str) -> dict:
    """Ataque y defensa de los ratings como puntos (o carreras) sobre el promedio. Defensa positiva: le quita al rival."""
    return {"att": round(r._b(f"off:{team}"), 2), "def": round(r._b(f"def:{team}"), 2), "known": f"off:{team}" in r.cols}


def _base(sport: str, gid, league: str, date: dt.date, kickoff, home: str, away: str) -> dict:
    return {"sport": sport, "id": str(gid), "league": league, "date": date.isoformat(), "kickoff": kickoff,
            "home": home, "away": away}


def goals_game(sport: str, gid, league: str, date: dt.date, kickoff, home: str, away: str, mdl, played: list[dict],
               odds: dict | None = None, neutral: bool = False) -> dict:
    """Partido de fútbol: goles esperados del modelo de equipos (Dixon-Coles)."""
    l, m = mdl.rates(home, away)
    if neutral:                       # sin localía: se reparte la ventaja
        l, m = l / mdl.home_adv ** 0.5, m * mdl.home_adv ** 0.5
    g = _base(sport, gid, league, date, kickoff, home, away)
    g["model"] = {"type": "goals", "l": round(float(l), 4), "m": round(float(m), 4), "rho": round(float(mdl.rho), 3),
                  "home_adv": round(float(mdl.home_adv), 3), "base": round(float(mdl.base), 3)}
    g["teams"] = {side: {**goals_team(mdl, t), **_recent(played, t, date, "hg", "ag")} for side, t in (("home", home), ("away", away))}
    g["odds"] = {k: round(float(v), 3) for k, v in (odds or {}).items() if v}
    return g


def football_odds(f: dict) -> dict:
    """Momio promedio del mercado de football-data: 1X2 y más/menos de 2.5."""
    out = dict(zip(("1", "X", "2"), f.get("avg_1x2") or ()))
    out.update(zip(("o2.5", "u2.5"), f.get("avg_ou") or ()))
    return out


def points_game(sport: str, gid, league: str, date: dt.date, kickoff, home: str, away: str, home_name: str, away_name: str,
                r, played: list[dict], g: dict, kind: str, **params) -> dict:
    """NFL ("normal") o MLB ("nb") con los ratings de equipos, sin jugadores ni covariables."""
    eh, ea = r.expected(home, away, neutral=g.get("neutral", False))
    out = _base(sport, gid, league, date, kickoff, home_name, away_name)
    out["model"] = {"type": kind, "h": round(float(eh), 3), "a": round(float(ea), 3),
                    "mu": round(r._b("mu"), 3), **params}
    out["teams"] = {side: {**ratings_team(r, t), **_recent(played, t, date, "hs", "as")} for side, t in (("home", home), ("away", away))}
    return out


def nfl_odds(g: dict) -> tuple[dict, dict]:
    """Momios de nflverse con las claves de la app, y las líneas de spread y total."""
    odds, lines = {"ml:H": g.get("ml_h"), "ml:A": g.get("ml_a")}, {}
    if g.get("spread") is not None:
        L = g["spread"]                                # positivo: el local es favorito por L puntos
        lines["spread"] = L
        odds[f"sp:H:{-L:g}"], odds[f"sp:A:{L:g}"] = g.get("sp_h"), g.get("sp_a")
    if g.get("total") is not None:
        lines["total"] = g["total"]
        odds[f"ou:o:{g['total']:g}"], odds[f"ou:u:{g['total']:g}"] = g.get("over"), g.get("under")
    return {k: round(float(v), 3) for k, v in odds.items() if v}, lines
