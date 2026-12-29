"""Jornada en curso: las apuestas de la siguiente jornada no salen hasta que termine la actual.

Así el modelo y el simulador usan la jornada completa antes de opinar sobre la que sigue.

- Fútbol (ligas y Champions): football-data y ESPN no dicen a qué jornada pertenece cada partido, así que se
  deduce del calendario de cada liga. Ordenados por hora, los próximos partidos siguen en la misma jornada hasta
  que (a) un equipo vuelve a aparecer, (b) hay un hueco de 3 días o más sin partidos de esa liga, o (c) hay un hueco
  de 2 días y algún equipo de la jornada vuelve a jugar después de él. Lo que viene después es la siguiente
  jornada y se guarda. Cuando los partidos de la jornada actual quedan en días
  pasados, la siguiente pasa a ser la actual.
- NFL: nflverse sí trae la semana. La semana actual es la más vieja que tiene partidos sin marcador; las
  siguientes salen cuando todos sus partidos tienen marcador.
"""
from __future__ import annotations

import datetime as dt
from typing import Callable

GAP_DAYS = 2        # con este hueco (domingo → martes) se revisa si es otra jornada; con uno mayor siempre lo es
STALE_DAYS = 3      # un partido de NFL sin marcador de hace más días se da por cancelado y no detiene la semana


def _when(f: dict):
    return f["date"], f.get("time") or ""


def split(fixtures: list[dict], when: Callable = _when) -> tuple[list[dict], list[dict]]:
    """Separa los próximos partidos de UNA liga en (jornada actual, lo que viene después).

    Un hueco de exactamente 2 días puede ser parte de la misma jornada (sábado y el partido del lunes), así que
    ahí sólo se corta si algún equipo de la jornada actual vuelve a jugar en los días que siguen al hueco.
    """
    fs = sorted(fixtures, key=when)
    teams, cur = set(), []
    for i, f in enumerate(fs):
        if cur:
            gap = (f["date"] - cur[-1]["date"]).days
            if {f["home"], f["away"]} & teams or gap > GAP_DAYS:
                return cur, fs[i:]
            if gap == GAP_DAYS:
                after = []                               # los partidos que siguen al hueco, hasta el siguiente hueco
                for g in fs[i:]:
                    if after and (g["date"] - after[-1]["date"]).days >= GAP_DAYS:
                        break
                    after.append(g)
                if any({g["home"], g["away"]} & teams for g in after):
                    return cur, fs[i:]
        cur.append(f)
        teams |= {f["home"], f["away"]}
    return cur, []


def current(fixtures: list[dict], when: Callable = _when, league: Callable = lambda f: f["league"]) -> tuple[list[dict], dict]:
    """Sólo los partidos de la jornada actual de cada liga, en el orden original, y lo guardado por liga."""
    by_league = {}
    for f in fixtures:
        by_league.setdefault(league(f), []).append(f)
    keep, held = set(), {}
    for lg, fs in by_league.items():
        cur, nxt = split(fs, when)
        keep |= {id(f) for f in cur}
        if nxt:
            held[lg] = nxt
    return [f for f in fixtures if id(f) in keep], held


def nfl_week(games: list[dict], today: dt.date) -> tuple[int, int] | None:
    """(temporada, semana) más vieja con partidos sin marcador; None si no queda ninguno."""
    pending = [(g["season"], g["week"]) for g in games if g["hs"] is None and g["date"] >= today - dt.timedelta(days=STALE_DAYS)]
    return min(pending) if pending else None


NFL_ROUNDS = {"WC": "la ronda de comodines", "DIV": "la ronda divisional", "CON": "las finales de conferencia", "SB": "el Super Bowl"}


def nfl_name(games: list[dict], week: tuple[int, int]) -> str:
    kind = next((g["type"] for g in games if (g["season"], g["week"]) == week), "REG")
    return NFL_ROUNDS.get(kind, f"la semana {week[1]}")


def league_list(names: list[str]) -> str:
    names = sorted(set(names))
    if len(names) > 3:
        return f"{len(names)} ligas"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " y " + names[-1]
