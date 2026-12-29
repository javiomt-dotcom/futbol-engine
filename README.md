# Futbol Engine

Calcula probabilidades de las cinco grandes ligas europeas con un modelo Dixon-Coles, las compara con los momios y registra dónde cree ver valor. No es asesoría financiera.

**Estado: sólo papel.** En el backtest el modelo no le ganó al mercado, así que los picks se registran para medirlos, no para apostar.

## Partes

- `fx/data.py`: partidos y momios de football-data.co.uk.
- `fx/model.py`: modelo de goles.
- `fx/value.py`: margen de la casa, valor esperado y tamaño de apuesta.
- `backtest.py`: validación walk-forward; guarda `backtest_result.json`.
- `daily.py`: califica picks, busca nuevos, los guarda en `paper_picks.csv` y avisa por Telegram.
- `parlays.py` y `export.py`: las selecciones más probables de cada deporte para la app (`docs/`), y el historial de lo recomendado con su resultado (`record.json`).
- `fx/jornada.py`: las apuestas de la siguiente jornada no salen hasta que termine la actual. En NFL va por semana (nflverse) y espera a que todos los partidos tengan marcador. En las ligas de fútbol y la Champions la jornada se deduce del calendario: un equipo que repite, o un hueco de días en el que vuelve a jugar alguien de la jornada, marca la siguiente. Aplica a la app, al historial y a Telegram. NBA y MLB no esperan.

### Simulador de la app

- `fx/sim.py`: para cada partido por jugar, los parámetros del modelo **sólo de equipos** (ataque, defensa, localía y forma reciente; sin quarterbacks ni pitchers) y el perfil de cada equipo. `export.py` los guarda en `docs/data.json` como `games`.
- `docs/sim.js`: juega cada partido miles de veces en el navegador con esos parámetros y calcula todos los mercados, la distribución de marcadores y la probabilidad conjunta de un parlay (las selecciones del mismo partido se revisan en las mismas simulaciones).
- `tests/sim_check.mjs`: comprueba que el simulador da lo mismo que Python: `python tests/test_engine.py fixtures > f.json && node tests/sim_check.mjs f.json`.
- `backtest_equipos.py`: cuánto se pierde en NFL y MLB al quitar quarterback y pitcher abridor (el simulador no los usa). Sólo informa.
- Las selecciones que se registran en papel (`record.json`) siguen saliendo del modelo de antes, sin cambios.

### Otros deportes (sólo probabilidad, sin buscar valor)

- `fx/champions.py`: Champions League. La fuerza de cada equipo sale sólo de partidos europeos (Champions, Europa, Conference y previas) de ESPN; el historial vive en `euro_history.json`. Backtest: `backtest_champions.py`.
- `fx/nfl.py`: NFL con calendario, marcadores, líneas y quarterbacks titulares de nflverse; ratings de ataque y defensa más quarterback, descanso y estadio techado (`fx/ratings.py`). Backtest con momios de cierre: `backtest_nfl.py`.
- `fx/nba.py`: NBA con el scoreboard de ESPN; ratings de ataque y defensa sólo por equipo más el cansancio de back-to-back. El historial vive en `nba_history.json`. Por ahora sólo alimenta el simulador: no registra picks en papel. `python backtest_nba.py` elige los parámetros y guarda `backtest_nba.json`; mientras no exista se usan valores provisionales.
- `fx/mlb.py`: MLB con la API pública de MLB, incluido el pitcher abridor. Backtest: `backtest_mlb.py`.
- Fútbol sin alineaciones ni lesiones: no hay historial gratis para comprobar si mejoran el modelo.
- Para Champions y MLB no hay momios históricos gratis: sus backtests miden acierto y calibración, no ganancia.

## Uso

```bash
pip install -r requirements.txt
python tests/test_engine.py
python backtest.py
python daily.py
```

Para la corrida automática, sube el repo a GitHub y crea los secretos `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID`. El workflow corre todos los días a las 07:00 y 12:00 UTC.

## Para quitar el modo papel

`daily.validated` exige, en las temporadas de prueba y en los dos mercados: al menos 500 apuestas, CLV positivo y un intervalo de confianza del ROI al 95% por encima de cero.
