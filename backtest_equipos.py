"""¿Cuánto se pierde al simular sólo con equipos? Compara, en las temporadas de prueba, el modelo elegido
(con quarterback o pitcher abridor) contra el mismo modelo sin jugadores, que es el que usa el simulador de la app.

No elige nada ni cambia los JSON de los backtests: sólo informa. `python backtest_equipos.py`
"""
from __future__ import annotations

import json
import math
import sys

import backtest_mlb
import backtest_nfl
from fx import mlb, nfl


def main():
    out = {}
    gs = nfl.games()
    for name, rp in (("con quarterback", nfl.RIDGE_QB), ("sólo equipos", None)):
        ps = backtest_nfl.predictions(gs, backtest_nfl.TEST, nfl.HALF_LIFE, nfl.RIDGE, rp)
        out[f"NFL {name}"] = {"partidos": len(ps), "logloss": round(backtest_nfl.logloss(ps, nfl.SD_MARGIN), 4)}
        print(f"NFL {name}: {out[f'NFL {name}']}", flush=True)
    out["NFL mercado"] = {"logloss": round(backtest_nfl.market_logloss(ps), 4)}
    gs = []
    for y in range(backtest_mlb.DEV.start - mlb.YEARS, backtest_mlb.TEST.stop):
        gs += mlb.season(y)
    for name, rp in (("con pitcher abridor", mlb.RIDGE_SP), ("sólo equipos", None)):
        ps = backtest_mlb.predictions(gs, backtest_mlb.TEST, mlb.HALF_LIFE, mlb.RIDGE, rp)
        out[f"MLB {name}"] = {"partidos": len(ps), "logloss": round(backtest_mlb.logloss(ps, mlb.DISPERSION), 4)}
        print(f"MLB {name}: {out[f'MLB {name}']}", flush=True)
    out["MLB moneda"] = {"logloss": round(math.log(2), 4)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
