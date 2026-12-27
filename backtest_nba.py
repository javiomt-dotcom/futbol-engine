"""Backtest walk-forward de la NBA, reajustando cada lunes, sólo con equipos (más el cansancio de back-to-back).

Se eligen vida media y ridge con 2022-23 y 2023-24 (desarrollo) y se juzga una vez con 2024-25 y 2025-26 (prueba).
No hay momios históricos gratis: se mide calibración y acierto, no ganancia. Guarda backtest_nba.json,
que fx/nba.py usa en lugar de los valores provisionales.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys

import numpy as np

from fx import nba

DEV, TEST = (2022, 2023), (2024, 2025)
GRID = [(hl, rd) for hl in (45, 90, 180) for rd in (2.0, 5.0, 20.0)]


def season_of(d: dt.date) -> int:
    return d.year if d.month >= 8 else d.year - 1


def predictions(gs, seasons, hl, rd):
    weeks = {}
    for g in gs:
        if season_of(g["date"]) in seasons:
            weeks.setdefault(g["date"] - dt.timedelta(days=g["date"].weekday()), []).append(g)
    out = []
    for monday in sorted(weeks):
        r = nba.fit(gs, monday, hl, rd)
        out += [{**g, "eh": r.expected_game(g)[0], "ea": r.expected_game(g)[1]} for g in weeks[monday]]
    return out


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def logloss(ps, sd):
    return float(np.mean([-math.log(min(max(phi((p["eh"] - p["ea"]) / sd) if p["hs"] > p["as"] else 1 - phi((p["eh"] - p["ea"]) / sd), 1e-6), 1 - 1e-6))
                          for p in ps]))


def sds(ps):
    return (float(np.std([p["hs"] - p["as"] - (p["eh"] - p["ea"]) for p in ps])),
            float(np.std([p["hs"] + p["as"] - (p["eh"] + p["ea"]) for p in ps])))


def calibration(ps, sd):
    """Por tramos de probabilidad del favorito: cuánto dijo el modelo y cuánto pasó."""
    out = {}
    for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
        sel = [(q, w) for q, w in ((max(phi((p["eh"] - p["ea"]) / sd), 1 - phi((p["eh"] - p["ea"]) / sd)),
                                    (p["hs"] > p["as"]) == (p["eh"] >= p["ea"])) for p in ps) if lo <= q < lo + 0.1]
        if sel:
            out[f"{int(lo * 100)}-{int(lo * 100) + 10}%"] = {"n": len(sel), "p_media": round(float(np.mean([q for q, _ in sel])), 4),
                                                            "acierto": round(float(np.mean([w for _, w in sel])), 4)}
    return out


def main():
    played, _ = nba.update(dt.date.today())
    gs = nba.with_rest(sorted(played, key=lambda g: g["date"]))
    best = None
    for hl, rd in GRID:
        ps = predictions(gs, DEV, hl, rd)
        sd_m, sd_t = sds(ps)
        ll = logloss(ps, sd_m)
        print(f"desarrollo vida media {hl} ridge {rd}: log-loss {ll:.4f} (sd margen {sd_m:.1f}, total {sd_t:.1f})", flush=True)
        if best is None or ll < best[0]:
            best = (ll, hl, rd, sd_m, sd_t)
    _, hl, rd, sd_m, sd_t = best
    test = predictions(gs, TEST, hl, rd)
    report = {"elegido": {"half_life": hl, "ridge": rd, "sd_margin": round(sd_m, 2), "sd_total": round(sd_t, 2)},
              "prueba": {"partidos": len(test), "logloss_modelo": round(logloss(test, sd_m), 4), "logloss_moneda": round(math.log(2), 4),
                         "calibración del favorito": calibration(test, sd_m)}}
    with open("backtest_nba.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
