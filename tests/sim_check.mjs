// Compara el simulador de la app (docs/sim.js) con las probabilidades exactas de Python.
// Uso: python tests/test_engine.py fixtures > /tmp/f.json && node tests/sim_check.mjs /tmp/f.json
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
const Sim = createRequire(import.meta.url)("../docs/sim.js");
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const N = 400000;
let bad = 0, checked = 0;
for (const {game, exact} of cases) {
  const sim = Sim.simulate(game, N, 7), ms = Object.fromEntries(Sim.markets(game).map(m => [m.key, m]));
  for (const [key, p] of Object.entries(exact)) {
    if (!ms[key]) { console.log(`${game.sport}: falta el mercado ${key}`); bad++; continue; }
    const q = Sim.prob(sim, ms[key].test), tol = 4 * Math.sqrt(p * (1 - p) / N) + 0.002;
    checked++;
    if (Math.abs(q - p) > tol) { console.log(`${game.sport} ${key}: simulado ${q.toFixed(4)} vs exacto ${p.toFixed(4)}`); bad++; }
  }
}
// Parlay del mismo partido: la conjunta simulada debe ser exacta para eventos anidados.
const g = cases[0].game, ms = Object.fromEntries(Sim.markets(g).map(m => [m.key, {...m, game: g}]));
const sims = {[g.id]: Sim.simulate(g, N, 3)};
const pr = Sim.parlay([ms["1"], ms["1X"]], sims);
if (Math.abs(pr.joint - Sim.prob(sims[g.id], ms["1"].test)) > 1e-9) { console.log("parlay anidado mal"); bad++; }
if (Sim.parlay([ms["1"], ms["2"]], sims).joint !== 0) { console.log("parlay imposible mal"); bad++; }
console.log(bad ? `${bad} diferencias` : `ok: ${checked} mercados coinciden con Python`);
process.exit(bad ? 1 : 0);
