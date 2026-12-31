/* The weather and the northern lights that are really forecast. No key, no account, nothing is sent
   except the place on the map. Weather: Open-Meteo (CC BY 4.0). Northern lights: NOAA OVATION, public domain. */
(function () {
const U = 'https://api.open-meteo.com/v1/forecast?latitude=69.62&longitude=19.0&elevation=670&models=metno_seamless,icon_seamless,gfs_seamless&timeformat=unixtime&timezone=UTC&wind_speed_unit=ms&past_days=1&forecast_days=3&hourly=';
const VARS = ['temperature_2m', 'cloud_cover_low', 'cloud_cover_mid', 'cloud_cover_high', 'snowfall', 'rain', 'snow_depth', 'relative_humidity_2m', 'wind_speed_10m', 'wind_direction_10m'];
const OV = 'https://services.swpc.noaa.gov/json/ovation_aurora_latest.json', HOUR = 36e5, MIN = 6e4;
let W = null, A = null, tell = () => { };
const keep = (k, v) => { try { localStorage.setItem('tromso.' + k, JSON.stringify(v)); } catch (e) { } }, had = k => { try { return JSON.parse(localStorage.getItem('tromso.' + k)); } catch (e) { return null; } };
async function get(u) { const c = new AbortController(), t = setTimeout(() => c.abort(), 20000); try { const r = await fetch(u, { signal: c.signal, credentials: 'omit', referrerPolicy: 'no-referrer' }); if (!r.ok) throw new Error(r.status); return await r.json(); } finally { clearTimeout(t); } }
async function weather() { const j = await get(U + VARS.join(',')); if (!j.hourly || !j.hourly.time) throw new Error('shape'); /* clouds: the mean of three models, because one alone is often wrong on this coast; everything else from MET Norway's */
  const of = (v, m) => j.hourly[v + '_' + m] || [], M = ['metno_seamless', 'icon_seamless', 'gfs_seamless'];
  W = { got: Date.now(), t: j.hourly.time.map(x => x * 1000), h: VARS.map(v => v.startsWith('cloud') ? j.hourly.time.map((_, i) => { const a = M.map(m => of(v, m)[i]).filter(x => x != null); return a.length ? a.reduce((p, q) => p + q, 0) / a.length : null; }) : of(v, M[0])) };
  if (!W.h[1].some(x => x != null)) throw new Error('no clouds'); keep('w2', W); }
async function lights() { const j = await get(OV), g = new Float32Array(41 * 21); let max = 0; for (const c of j.coordinates) { const lo = c[0], la = c[1]; if (lo <= 40 && la >= 60 && la <= 80) { g[(la - 60) * 41 + lo] = c[2]; if (lo >= 5 && lo <= 33 && la >= 65 && la <= 78) max = Math.max(max, c[2]); } }
  A = { got: Date.now(), at: Date.parse(j['Forecast Time']) || Date.now(), g: Array.from(g), max }; keep('a', A); }
function put() { if (!A || !window.Tromso) return; const f = new Float32Array(41 * 21 * 4); for (let i = 0; i < A.g.length; i++) f[4 * i] = A.g[i]; Tromso.engine.setOval(f); }
const every = { w: 20 * MIN, a: 10 * MIN }; let tw = 0, ta = 0, on = false;
async function round() { const n = Date.now(); if (n - tw > every.w) { tw = n; try { await weather(); } catch (e) { tw = n - every.w + 2 * MIN; } } if (n - ta > every.a) { ta = n; const s = Astro.sun(n, VIEW.lat, VIEW.lon).el; if (s < -4) try { await lights(); put(); } catch (e) { ta = n - every.a + 2 * MIN; } } tell(); }
const lin = (a, b, f) => a == null || b == null ? (a == null ? b : a) : a + (b - a) * f;
window.Live = {
  start(cb) { if (on) return; on = true; tell = cb; const n = Date.now(), w = had('w2'), a = had('a'); if (w && n - w.got < 12 * HOUR) { W = w; } if (a && n - a.got < 1.5 * HOUR) { A = a; put(); }
    round(); setInterval(() => { if (!document.hidden) round(); }, MIN); document.addEventListener('visibilitychange', () => { if (!document.hidden) round(); }); addEventListener('online', () => { tw = ta = 0; round(); }); },
  /* the forecast is used for the hours it covers; a stored one for twelve hours; after that none */
  has(ms) { return !!W && Date.now() - W.got < 12 * HOUR && ms >= W.t[0] && ms < W.t[W.t.length - 1]; },
  at(ms) { if (!this.has(ms)) return null; const i = Math.max(0, Math.min(W.t.length - 2, Math.floor((ms - W.t[0]) / HOUR))), f = (ms - W.t[i]) / HOUR, v = k => lin(W.h[k][i], W.h[k][i + 1], f) || 0, near = (k, d) => { const x = W.h[k][f < .5 ? i : i + 1]; return x == null ? d : x; };
    const fall = v(4), rain = v(5), damp = near(7, 80), sp = v(8), dir = near(9, 230) * Math.PI / 180, fresh = (() => { let s = 0, w = -9; for (let k = Math.max(0, i - 30); k <= i; k++) { s += W.h[4][k] || 0; w = Math.max(w, W.h[0][k] ?? -9); } return Math.min(1, .25 + s / 5) * (w > 2 ? .4 : 1); })();
    const wet = Math.min(1, Math.max(fall > .02 ? .35 + fall * .5 : 0, rain > .05 ? .3 + rain * .25 : 0, damp > 96 && v(1) > 60 ? (damp - 96) * .15 : 0)); /* the top stands in the cloud: thinner than in life, so that the window never goes blank */
    return { low: v(1) / 100, mid: v(2) / 100, high: v(3) / 100, wind: [-Math.sin(dir) * sp, -Math.cos(dir) * sp], windS: sp, snowfall: fall > .02 ? fall : 0, vis: wet > 0 ? Math.max(1.6, Math.min(26 / (1 + 7 * fall + 2.5 * rain), damp > 96 ? 9 : 60)) : 90, wet, snow: near(6, null), fresh, aurora: this.lit(ms) }; },
  lit(ms) { return !!A && Math.abs(ms - A.at) < 2 * HOUR && A.max >= 6; },
  strong() { return !!A && A.max >= 12; },
  state(ms) { return this.has(ms) ? 'live' : (W && Date.now() - W.got < 12 * HOUR ? 'beyond' : 'none'); },
  raw() { return { W, A }; }
};
})();
