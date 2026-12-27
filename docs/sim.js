// Motor de simulación de la app: toma los parámetros por equipo de data.json y juega cada partido miles de veces.
// Reproduce los modelos de Python (fx/model.py, fx/nfl.py, fx/mlb.py); tests/sim_check.mjs compara ambos.
(function (root) {
  "use strict";
  const MAX_GOALS = 10;

  // Generador con semilla (mulberry32): la misma semilla da la misma simulación.
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function hash(s) {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
    return h >>> 0;
  }
  function normal(r) {
    let u = 0;
    while (u === 0) u = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  }
  function poisson(r, lam) {
    if (lam > 40) return Math.max(0, Math.round(lam + Math.sqrt(lam) * normal(r)));
    const L = Math.exp(-lam);
    let k = 0, p = 1;
    do { k++; p *= r(); } while (p > L);
    return k - 1;
  }
  function gamma(r, k) {                 // Marsaglia-Tsang, k >= 1
    const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      let x, v;
      do { x = normal(r); v = 1 + c * x; } while (v <= 0);
      v = v * v * v;
      const u = r();
      if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }
  const negbin = (r, mean, k) => poisson(r, gamma(r, k) * Math.max(mean, 0.5) / k);   // varianza = media + media²/k

  // Dixon-Coles: Poisson por lado con la corrección de los marcadores bajos, igual que fx/model.py.
  function scoreMatrix(l, m, rho) {
    const f = [1];
    for (let k = 1; k <= MAX_GOALS; k++) f.push(f[k - 1] * k);
    const p = [];
    let s = 0;
    for (let i = 0; i <= MAX_GOALS; i++) {
      p.push([]);
      for (let j = 0; j <= MAX_GOALS; j++) {
        let t = 1;
        if (i === 0 && j === 0) t = Math.max(1 - l * m * rho, 1e-6);
        else if (i === 0 && j === 1) t = Math.max(1 + l * rho, 1e-6);
        else if (i === 1 && j === 0) t = Math.max(1 + m * rho, 1e-6);
        else if (i === 1 && j === 1) t = Math.max(1 - rho, 1e-6);
        const v = Math.exp(-l) * l ** i / f[i] * Math.exp(-m) * m ** j / f[j] * t;
        p[i].push(v);
        s += v;
      }
    }
    return p.map(row => row.map(v => v / s));
  }

  function nbPmf(mean, k, max = 30) {
    mean = Math.max(mean, 0.5);
    const q = k / (k + mean), out = [q ** k];
    for (let n = 1; n <= max; n++) out.push(out[n - 1] * (n + k - 1) / n * (1 - q));
    return out;
  }
  // MLB: si empatan, hay extra innings; el local gana con la misma ventaja que en tiempo regular (como fx/mlb.py).
  function extraShare(mh, ma, k) {
    const ph = nbPmf(mh, k), pa = nbPmf(ma, k);
    let win = 0, lose = 0;
    for (let i = 0; i < ph.length; i++) for (let j = 0; j < pa.length; j++) {
      if (i > j) win += ph[i] * pa[j]; else if (i < j) lose += ph[i] * pa[j];
    }
    return win / (win + lose);
  }

  // Juega el partido n veces. Devuelve los marcadores de cada simulación.
  function simulate(g, n, seed) {
    const r = rng(seed === undefined ? hash(g.id) : seed), M = g.model, h = new Float32Array(n), a = new Float32Array(n);
    if (M.type === "goals") {
      const p = scoreMatrix(M.l, M.m, M.rho), cdf = [], cells = [];
      let c = 0;
      for (let i = 0; i <= MAX_GOALS; i++) for (let j = 0; j <= MAX_GOALS; j++) { c += p[i][j]; cdf.push(c); cells.push([i, j]); }
      for (let s = 0; s < n; s++) {
        const u = r() * c;
        let lo = 0, hi = cdf.length - 1;
        while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi = mid; }
        h[s] = cells[lo][0]; a[s] = cells[lo][1];
      }
    } else if (M.type === "normal") {
      // Margen y total normales e independientes, con las desviaciones del backtest (como fx/nfl.py).
      for (let s = 0; s < n; s++) {
        const mg = M.h - M.a + M.sd_m * normal(r), tot = M.h + M.a + M.sd_t * normal(r);
        h[s] = (tot + mg) / 2; a[s] = (tot - mg) / 2;
      }
    } else if (M.type === "nb") {
      const share = extraShare(M.h, M.a, M.k);
      for (let s = 0; s < n; s++) {
        let x = negbin(r, M.h, M.k), y = negbin(r, M.a, M.k);
        if (x === y) { if (r() < share) x++; else y++; }       // el ganador de extra innings suele ganar por una
        h[s] = x; a[s] = y;
      }
    }
    return {n, h, a};
  }

  // Mercados de cada deporte. `core` son los que se usan para sugerir parlays.
  const half = x => Math.floor(x) + 0.5;
  const sgn = x => (x > 0 ? "+" : "") + x;
  function markets(g) {
    const H = g.home, A = g.away, M = g.model, out = [];
    const add = (group, key, label, test, core = false) => out.push({group, key, label, test, core});
    if (M.type === "goals") {
      add("Resultado", "1", `Gana ${H}`, (x, y) => x > y, true);
      add("Resultado", "X", "Empate", (x, y) => x === y, true);
      add("Resultado", "2", `Gana ${A}`, (x, y) => x < y, true);
      add("Doble oportunidad", "1X", `${H} o empate`, (x, y) => x >= y, true);
      add("Doble oportunidad", "X2", `${A} o empate`, (x, y) => x <= y, true);
      add("Doble oportunidad", "12", "No hay empate", (x, y) => x !== y, true);
      for (const L of [0.5, 1.5, 2.5, 3.5, 4.5]) {
        add("Goles del partido", `o${L}`, `Más de ${L} goles`, (x, y) => x + y > L, L === 1.5 || L === 2.5);
        add("Goles del partido", `u${L}`, `Menos de ${L} goles`, (x, y) => x + y < L, L === 1.5 || L === 2.5);
      }
      add("Ambos anotan", "btts", "Ambos anotan", (x, y) => x > 0 && y > 0, true);
      add("Ambos anotan", "nobtts", "No anotan ambos", (x, y) => x === 0 || y === 0, true);
      for (const L of [0.5, 1.5, 2.5]) {
        add("Goles por equipo", `h:o${L}`, `${H} más de ${L}`, (x) => x > L);
        add("Goles por equipo", `a:o${L}`, `${A} más de ${L}`, (x, y) => y > L);
      }
      add("Goles por equipo", "h:u0.5", `${H} no anota`, (x) => x === 0);
      add("Goles por equipo", "a:u0.5", `${A} no anota`, (x, y) => y === 0);
      for (const L of [-2.5, -1.5, 1.5]) add("Hándicap", `hc:H:${L}`, `${H} ${sgn(L)}`, (x, y) => x - y + L > 0);
      for (const L of [-2.5, -1.5, 1.5]) add("Hándicap", `hc:A:${L}`, `${A} ${sgn(L)}`, (x, y) => y - x + L > 0);
    } else {
      const unit = M.type === "normal" ? "puntos" : "carreras", lines = g.lines || {};
      add("Ganador", "ml:H", `Gana ${H}`, (x, y) => x > y, true);
      add("Ganador", "ml:A", `Gana ${A}`, (x, y) => x < y, true);
      let spreads, totals, teamLines;
      if (M.type === "normal") {
        const mg = M.h - M.a, tot = M.h + M.a;
        spreads = new Set([-half(mg) - 7, -half(mg) - 3, -half(mg), -half(mg) + 3, -half(mg) + 7].map(v => Math.round(v * 2) / 2));
        if (lines.spread !== undefined) spreads.add(-lines.spread);
        totals = new Set([half(tot) - 7, half(tot) - 3, half(tot), half(tot) + 3, half(tot) + 7]);
        if (lines.total !== undefined) totals.add(lines.total);
        teamLines = [[half(M.h) - 3, half(M.h), half(M.h) + 3], [half(M.a) - 3, half(M.a), half(M.a) + 3]];
      } else {
        spreads = new Set([-1.5, 1.5]);
        totals = new Set([6.5, 7.5, 8.5, 9.5, 10.5]);
        teamLines = [[2.5, 3.5, 4.5, 5.5], [2.5, 3.5, 4.5, 5.5]];
      }
      const name = M.type === "normal" ? "Spread" : "Run line";
      for (const L of [...spreads].sort((x, y) => x - y)) {
        const core = M.type === "nb" || L === -lines.spread;
        add(name, `sp:H:${L}`, `${H} ${sgn(L)}`, (x, y) => x - y + L > 0, core);
        add(name, `sp:A:${-L}`, `${A} ${sgn(-L)}`, (x, y) => y - x - L > 0, core);
      }
      for (const T of [...totals].sort((x, y) => x - y)) {
        const core = T === lines.total;
        add("Total", `ou:o:${T}`, `Más de ${T} ${unit}`, (x, y) => x + y > T, core);
        add("Total", `ou:u:${T}`, `Menos de ${T} ${unit}`, (x, y) => x + y < T, core);
      }
      teamLines[0].forEach(T => add("Por equipo", `tt:H:o:${T}`, `${H} más de ${T}`, (x) => x > T));
      teamLines[1].forEach(T => add("Por equipo", `tt:A:o:${T}`, `${A} más de ${T}`, (x, y) => y > T));
    }
    return out;
  }

  // Momio de la casa para una selección. La doble oportunidad se arma con el 1X2 (como parlays.book_odds).
  function bookOdds(g, key) {
    const o = g.odds || {};
    if (o[key]) return o[key];
    if (["1X", "X2", "12"].includes(key) && [...key].every(k => o[k])) return 1 / [...key].reduce((s, k) => s + 1 / o[k], 0);
    return null;
  }

  function hits(sim, test) {
    const out = new Uint8Array(sim.n);
    for (let s = 0; s < sim.n; s++) out[s] = test(sim.h[s], sim.a[s]) ? 1 : 0;
    return out;
  }
  function prob(sim, test) {
    let k = 0;
    for (let s = 0; s < sim.n; s++) if (test(sim.h[s], sim.a[s])) k++;
    return k / sim.n;
  }
  // Error de Monte Carlo: la mitad del intervalo de 95% de una proporción.
  const moe = (p, n) => 1.96 * Math.sqrt(p * (1 - p) / n);

  // Probabilidad conjunta de un parlay: las selecciones del mismo partido se evalúan en las mismas simulaciones
  // (así entra su correlación); partidos distintos son independientes y se multiplican.
  function parlay(legs, sims) {
    const byGame = {};
    legs.forEach(l => (byGame[l.game.id] = byGame[l.game.id] || []).push(l));
    let joint = 1, indep = 1, varSum = 0;
    for (const id in byGame) {
      const sim = sims[id], ls = byGame[id];
      let k = 0;
      for (let s = 0; s < sim.n; s++) if (ls.every(l => l.test(sim.h[s], sim.a[s]))) k++;
      const pg = k / sim.n;
      joint *= pg;
      ls.forEach(l => (indep *= prob(sim, l.test)));
      varSum += pg > 0 ? (1 - pg) / (pg * sim.n) : 0;      // varianza relativa del producto (método delta)
    }
    return {joint, indep, moe: 1.96 * joint * Math.sqrt(varSum), games: Object.keys(byGame).length};
  }

  const Sim = {rng, hash, scoreMatrix, simulate, markets, bookOdds, hits, prob, moe, parlay, extraShare};
  if (typeof module !== "undefined" && module.exports) module.exports = Sim;
  root.Sim = Sim;
})(typeof self !== "undefined" ? self : this);
