"""Genera docs/data.json, los datos que muestra la app."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys

import parlays
from fx import champions, jornada, mlb, nba, nfl, sim
from terminal import HISTORY, LEAGUE_NAMES

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "docs", "data.json")
RECORD = os.path.join(ROOT, "record.json")
SHOWN = 10          # apuestas individuales que muestra la app
RECORD_DAYS = 60    # días de recomendaciones que se mandan a la app; el resumen cuenta todas
RECORD_START = "2026-12-28"   # el historial empezó de nuevo con la app remasterizada; lo anterior queda en el historial de git
SPORTS = {"futbol": "Fútbol", "champions": "Champions", "nfl": "NFL", "mlb": "MLB", "nba": "NBA"}
ALL = "todas"       # pestaña que junta las selecciones de todos los deportes
NAMES = {ALL: "Recomendaciones", **SPORTS}


def _last_sunday(year: int, month: int) -> dt.date:
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() + 1) % 7)


def kickoff_utc(date: dt.date, time: str) -> str | None:
    """Los horarios de la fuente están en hora del Reino Unido; el cambio de hora es a la 1:00 UTC."""
    try:
        t = dt.datetime.strptime(time, "%H:%M").time()
    except ValueError:
        return None
    local = dt.datetime.combine(date, t)
    start = dt.datetime.combine(_last_sunday(date.year, 3), dt.time(1))
    end = dt.datetime.combine(_last_sunday(date.year, 10), dt.time(1))
    offset = 1 if start <= local - dt.timedelta(hours=1) < end else 0
    return (local - dt.timedelta(hours=offset)).isoformat() + "Z"


def row(x: dict) -> dict:
    return {"sport": "futbol", "date": x["date"].isoformat(), "kickoff": kickoff_utc(x["date"], x.get("time", "")),
            "league": LEAGUE_NAMES.get(x["league"], x["league"]), "home": x["home"], "away": x["away"],
            "pick": x["pick"], "key": x["key"], "p": round(x["p"], 4), "odds": x.get("odds")}


def is_open(r: dict, now: dt.datetime) -> bool:
    """Igual que la app: sin hora conocida, el partido sigue abierto hasta el final de su día."""
    if r["kickoff"]:
        return dt.datetime.fromisoformat(r["kickoff"].replace("Z", "+00:00")) > now
    return dt.date.fromisoformat(r["date"]) >= now.date()


def remember(record: list[dict], top: list[dict], mid: list[dict], now: dt.datetime, sport: str = "futbol", singles: bool = True) -> int:
    """Guarda lo que la app está mostrando de un deporte: las 10 individuales y los dos parlays. Cada partido entra una sola vez como individual."""
    made, added = now.date().isoformat(), 0
    match = lambda x: (x["date"], x["home"], x["away"])
    seen = {match(e["legs"][0]) for e in record if e["type"] == "single"}
    combos = {tuple(sorted(match(x) + (x["key"],) for x in e["legs"])) for e in record if e["type"] != "single"}
    leg = lambda x: {**x, "status": "pendiente", "score": None}
    top, mid = [x for x in top if is_open(x, now)], [x for x in mid if is_open(x, now)]
    for x in top[:SHOWN] if singles else []:
        if match(x) not in seen:
            record.append({"sport": sport, "type": "single", "made": made, "legs": [leg(x)], "status": "pendiente"})
            seen.add(match(x))
            added += 1
    for kind, xs in (("parlay_top", top), ("parlay_mid", mid)):
        legs = xs[:parlays.LEGS]
        sig = tuple(sorted(match(x) + (x["key"],) for x in legs))
        if len(legs) == parlays.LEGS and sig not in combos:
            record.append({"sport": sport, "type": kind, "made": made, "legs": [leg(x) for x in legs], "status": "pendiente"})
            combos.add(sig)
            added += 1
    return added


def _settle(x: dict, h: int, a: int):
    """Resultado de una selección; None es push (en NFL y MLB se devuelve la apuesta)."""
    if x.get("sport", "futbol") in ("nfl", "mlb"):
        return nfl.hit(x["key"], h, a)
    return parlays.hit(x["key"], h, a)


def grade(record: list[dict], played: list[dict], today: dt.date, results: dict | None = None, prices: dict | None = None) -> int:
    """Califica con el marcador real. Fútbol de liga: un partido movido se busca hasta 7 días después.
    Otros deportes: por id del partido; None en `results` significa que no se puede calificar (alargue).
    A los 14 días sin marcador queda sin resultado."""
    by_teams, results = {}, results or {}
    for m in played:
        by_teams.setdefault((m["home"], m["away"]), []).append(m)
    done = 0
    for e in record:
        for x in e["legs"]:
            day = dt.date.fromisoformat(x["date"])
            sport = x.get("sport", "futbol")
            score = None
            if sport == "futbol":
                ms = [m for m in by_teams.get((x["home"], x["away"]), []) if 0 <= (m["date"] - day).days <= 7]
                if ms:
                    m = min(ms, key=lambda m: m["date"])
                    score = (m["hg"], m["ag"])
                    if x.get("odds") is None:            # recomendaciones viejas: el promedio del mercado que trae el resultado
                        x["odds"] = parlays.market_odds(m, x["key"])
            elif x.get("odds") is None:
                x["odds"] = ((prices or {}).get(sport, {}).get(x.get("id")) or {}).get(x["key"])
            if x["status"] != "pendiente":
                continue
            if sport != "futbol" and x.get("id") in results.get(sport, {}):
                score = results[sport][x["id"]]
                if score is None:
                    x["status"] = "sin resultado"
                    continue
            if score:
                won = _settle(x, *score)
                x["status"], x["score"] = ("anulado" if won is None else "ganado" if won else "perdido"), f"{score[0]}-{score[1]}"
                done += 1
            elif (today - day).days > 14:
                x["status"] = "sin resultado"
        st = [x["status"] for x in e["legs"]]
        e["status"] = ("perdido" if "perdido" in st else "pendiente" if "pendiente" in st else "sin resultado" if "sin resultado" in st
                       else "ganado" if "ganado" in st else "anulado")
        price(e)
    return done


def price(e: dict):
    """Momio combinado, si pagaba el mínimo (momio ≥ 1/probabilidad) y ganancia por unidad apostada.
    Sin momio de la casa en alguna selección no se puede saber cuánto se ganó."""
    odds = [x.get("odds") for x in e["legs"]]
    if any(o is None for o in odds):
        e["odds"] = e["value"] = e["pnl"] = None
        return
    p = math.prod(x["p"] for x in e["legs"])
    e["odds"] = round(math.prod(odds), 3)
    e["value"] = e["odds"] >= 1 / p
    if e["status"] == "perdido":
        e["pnl"] = -1.0
    elif e["status"] in ("ganado", "anulado"):
        e["pnl"] = round(math.prod(x["odds"] for x in e["legs"] if x["status"] == "ganado") - 1, 3)
    else:
        e["pnl"] = None


def summary(record: list[dict]) -> dict:
    """Por deporte: individuales y parlays ganados, perdidos y pendientes. «todas» suma todo."""
    out = {}
    for sport in (ALL, *SPORTS):
        out[sport] = {}
        for name, kinds in (("singles", ("single",)), ("parlays", ("parlay_top", "parlay_mid"))):
            es = [e for e in record if e["type"] in kinds and sport in (ALL, e.get("sport", "futbol"))]
            st = [e["status"] for e in es]
            money = [e for e in es if e.get("pnl") is not None]
            value = [e for e in money if e.get("value")]
            out[sport][name] = {**{k: st.count(k) for k in ("ganado", "perdido", "pendiente")},
                                "bets": len(money), "profit": round(sum(e["pnl"] for e in money), 2),
                                "value_bets": len(value), "value_profit": round(sum(e["pnl"] for e in value), 2)}
    return out


def combined(sports: dict) -> dict:
    """Todas las selecciones de todos los deportes, de la más a la menos probable."""
    merge = lambda k: sorted((x for s in sports.values() for x in s.get(k, [])), key=lambda x: -x["p"])
    return {"matches": sum(s.get("matches", 0) for s in sports.values()), "top": merge("top"), "mid": merge("mid")}


def history() -> dict:
    """Cómo le fue a cada deporte en su backtest de prueba."""
    out = {"futbol": {"period": "2023-2025", "note": "Se midió sólo con 1X2 y más/menos de 2.5.",
                      "rows": [{"name": n, "count": c, "hit": h, "roi": r} for n, c, h, r in HISTORY]}}
    for sport, path, period in (("nfl", "backtest_nfl.json", "2022-2025"), ("champions", "backtest_champions.json", "2023-24 a 2025-26"),
                                ("mlb", "backtest_mlb.json", "2022-2025")):
        try:
            with open(os.path.join(ROOT, path), encoding="utf-8") as f:
                rep = json.load(f)["prueba"]
        except (OSError, KeyError, ValueError):
            continue
        rows = []
        for name, v in rep.items():
            if isinstance(v, dict) and "n" in v:
                rows.append({"name": name, "count": v["n"], "hit": round(v["acierto"] * 100, 1), "roi": round(v["roi"] * 100, 1)})
            elif isinstance(v, dict):
                rows += [{"name": f"{name}, {k}", "count": w["n"], "hit": round(w["acierto"] * 100, 1), "roi": None} for k, w in v.items()]
        note = "Con momios de cierre." if sport == "nfl" else "No hay momios históricos gratis: sólo se mide el acierto, no la ganancia."
        out[sport] = {"period": period, "note": note, "rows": rows}
    return out


def payload(sports: dict, now: dt.datetime, record: list[dict] = ()) -> dict:
    since = (now.date() - dt.timedelta(days=RECORD_DAYS)).isoformat()
    return {"generated_at": now.isoformat().replace("+00:00", "Z"), "legs": parlays.LEGS,
            "sports": {k: {"name": NAMES[k], "matches": v.get("matches", 0), "top": v.get("top", []), "mid": v.get("mid", []),
                           "status": v.get("status"), "hold": v.get("hold")} for k, v in {ALL: combined(sports), **sports}.items()},
            "record": [e for e in record if e["made"] >= since], "record_summary": summary(record), "history": history(),
            "games": games(sports, now)}


def load_record(path=RECORD) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [e for e in json.load(f) if e["made"] >= RECORD_START]


def futbol_games(fitted: dict, upcoming: list[dict], played: list[dict]) -> list[dict]:
    """Los partidos de liga para el simulador: goles esperados por equipo y el momio promedio del mercado."""
    out = []
    for f in upcoming:
        mdl = fitted.get(f["league"])
        if mdl:
            gid = f"{f['league']}:{f['date'].isoformat()}:{f['home']}:{f['away']}"
            mine = [m for m in played if m["league"] == f["league"]]
            out.append(sim.goals_game("futbol", gid, LEAGUE_NAMES.get(f["league"], f["league"]), f["date"],
                                      kickoff_utc(f["date"], f.get("time", "")), f["home"], f["away"], mdl, mine, sim.football_odds(f)))
    return out


def futbol(today: dt.date) -> dict:
    s = parlays.selections()
    out = {"matches": s["matches"], "top": [row(x) for x in s["top"]], "mid": [row(x) for x in s["mid"]], "played": s["played"],
           "sim": futbol_games(s["fitted"], s["upcoming"], s["played"])}
    if s.get("held"):
        names = jornada.league_list([LEAGUE_NAMES.get(lg, lg) for lg in s["held"]])
        out["hold"] = f"En {names}, la siguiente jornada aparece cuando termine la actual."
    return out


def games(sports: dict, now: dt.datetime) -> list[dict]:
    """Todos los partidos por empezar para el simulador, en orden de hora."""
    out = [g for s in sports.values() for g in s.get("sim", []) if is_open(g, now)]
    return sorted(out, key=lambda g: (g["kickoff"] or g["date"] + "T23:59:59Z", g["league"], g["home"]))


def main():
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    record = load_record()
    try:
        with open(OUT, encoding="utf-8") as f:
            prev = json.load(f)
        before = prev.get("sports") or {"futbol": {k: prev.get(k) for k in ("matches", "top", "mid")}}    # formato anterior: sólo fútbol
        prev_games = prev.get("games") or []
    except (OSError, ValueError):
        before, prev_games = {}, []
    sports, played, results, prices = {}, [], {}, {}
    for key, fn in (("futbol", futbol), ("champions", champions.selections), ("nfl", nfl.selections), ("mlb", mlb.selections), ("nba", nba.selections)):
        try:
            sports[key] = fn(now.date())
        except Exception as e:                       # una fuente caída no debe tumbar a los demás deportes
            print(f"{key}: no se pudieron cargar los datos ({e!r}); se conserva lo anterior")
            old = before.get(key) or {}
            sports[key] = {"matches": old.get("matches", 0), "top": old.get("top", []), "mid": old.get("mid", []),
                           "status": old.get("status") if old.get("top") else "No se pudieron cargar los datos. Se reintenta en la próxima actualización.",
                           "hold": old.get("hold")}
            sports[key]["stale"] = True
            sports[key]["sim"] = [g for g in prev_games if g.get("sport") == key]
        played += sports[key].get("played", [])
        results[key] = sports[key].get("results", {})
        prices[key] = sports[key].get("prices", {})
    graded = grade(record, played, now.date(), results, prices)
    fresh = {k: s for k, s in sports.items() if not s.get("stale")}
    added = sum(remember(record, s.get("top", []), s.get("mid", []), now, key) for key, s in fresh.items())
    mixed = combined(fresh)                          # los parlays mezclados; sus individuales ya se guardaron por deporte
    added += remember(record, mixed["top"], mixed["mid"], now, ALL, singles=False)
    with open(RECORD, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    out = payload(sports, now, record)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for key, s in out["sports"].items():
        print(f"{s['name']}: {s['matches']} partidos, {len(s['top'])} selecciones{' — ' + s['status'] if s['status'] else ''}")
    print(f"historial: {added} nuevas, {graded} calificadas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
