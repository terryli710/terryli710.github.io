(function () {
const { smooth, clamp, mix } = EngineUtil, DAY = 864e5, MIN = 6e4, V = window.VIEW, q = new URLSearchParams(location.search);
const canvas = document.getElementById('sky'), line = document.getElementById('line'), note = document.getElementById('note'), root = document.documentElement;
const words_ = document.getElementById('words'), tools = document.getElementById('tools'), about = document.getElementById('about');
/* saver: a screen saver, desktop: a desktop picture; both are only looked at. The packages for Mac and Windows say so in the address or on the html element. */
const saver = q.has('saver') || root.dataset.mode === 'saver', desktop = saver || q.has('desktop') || root.dataset.mode === 'desktop', still = matchMedia('(prefers-reduced-motion: reduce)');
const ZONE = 'Europe/Oslo'; let zh, fmtD, named = () => { };
function speak(l) { zh = l.toLowerCase().startsWith('zh'); root.lang = zh ? 'zh' : 'en'; fmtD = new Intl.DateTimeFormat(zh ? 'zh-CN' : 'en-GB', { timeZone: ZONE, day: 'numeric', month: 'long' }); }
speak(q.get('lang') || navigator.language || 'en'); if (desktop) root.classList.add('saver');
for (const a of about.querySelectorAll('.tongue')) { const p = new URLSearchParams(location.search); p.set('lang', a.lang); a.href = '?' + p; a.addEventListener('click', e => { e.preventDefault(); try { history.replaceState(null, '', a.href); } catch (e) { } speak(a.lang); about.querySelector('.text').focus({ preventScroll: true }); named(); }); }
if (q.has('about')) { root.classList.add('only'); about.show(); scrollTo(0, 0); return; } // the details alone, for the options of the screen saver
const fixedAz = V.fixedAz != null ? V.fixedAz : null;
const fmtT = new Intl.DateTimeFormat('en-GB', { timeZone: ZONE, hour: '2-digit', minute: '2-digit' });
const E = Engine(canvas, V, window.TEX, window.SKY, window.STARS);
if (!E) { document.body.classList.add('nogl'); }

/* ---------- where the sun is seen: the real skyline, the same line that is drawn ---------- */
const ridge = az => { const n = V.skyline.length, x = Astro.mod(az, 360) * n / 360 - .5, i = Math.floor(x), f = x - i; return mix(V.skyline[(i + n) % n], V.skyline[(i + 1) % n], f); };
/* "seen" means that at least a quarter of the height of the disc stands clear of the mountains */
const over = ms => { const s = Astro.sun(ms, V.lat, V.lon); return s.el + s.rad * .5 - ridge(s.az); };
const seenPart = (b) => { let k = 0; for (let i = -4; i <= 4; i++) if (b.el + b.rad * i / 4.5 > ridge(b.az)) k++; return k / 9; };
function nextChange(ms) { // when the sun next appears or disappears, short gaps behind a peak left out
  const up = over(ms) > 0, step = 3 * MIN, gap = 25 * MIN; let t = ms;
  const settle = (t0, st = step) => { let a = t0 - st, b = t0; for (let i = 0; i < 9; i++) { const m = (a + b) / 2; if ((over(m) > 0) === up) a = m; else b = m; } return b; };
  for (; t < ms + 1.5 * DAY; t += step) if ((over(t) > 0) !== up) { const c = settle(t); if (up && over(c + gap) > 0) { t += gap; continue; } return { up, t: c }; }
  for (let d = 0; d < 80; d++) { // a season: only the highest or the lowest hour of each day can change it
    const base = ms + (1.5 + d) * DAY; let best = base, val = up ? 1e9 : -1e9; for (let h = 0; h < 24; h++) { const e = Astro.sun(base + h * 36e5, V.lat, V.lon).true; if (up ? e < val : e > val) { val = e; best = base + h * 36e5; } }
    for (t = best - 150 * MIN; t < best + 150 * MIN; t += MIN) if ((over(t) > 0) !== up) { const c = settle(t, MIN); if (up && over(c + gap) > 0) { t += gap; continue; } return { up, t: c, season: true }; }
  } return { up, t: null };
}

/* ---------- the year on the ground: usual snow line and green, for days without a forecast ---------- */
const table = (x, l) => { for (let i = 1; i < l.length; i++) if (x <= l[i][0]) return mix(l[i - 1][1], l[i][1], (x - l[i - 1][0]) / (l[i][0] - l[i - 1][0])); return l[l.length - 1][1]; };
const doy = ms => { const d = new Date(ms); return (ms - Date.UTC(d.getUTCFullYear(), 0, 1)) / DAY + 1; };
const snowUsual = d => table(d, [[1, -400], [112, -400], [128, 0], [145, 260], [166, 560], [190, 950], [215, 1350], [245, 1500], [268, 1050], [288, 620], [306, 260], [322, -200], [340, -400], [367, -400]]);
const greenUsual = d => table(d, [[1, 0], [130, 0], [165, .85], [180, 1], [228, 1], [255, .55], [275, .1], [290, 0], [367, 0]]);
const freshUsual = d => table(d, [[1, .7], [70, .6], [110, .1], [300, .1], [325, .5], [340, .7], [367, .7]]);

/* ---------- time: now, or where the hand has moved it ---------- */
const S = { sh: 0, day: 0, min: 0, vD: 0, vM: 0, held: false, back: null, touched: 0, t0: performance.now(), fix: null };
let clock = () => Date.now(); const base = q.get('at') ? Date.parse(q.get('at')) : null; if (base) { const t0 = Date.now(); clock = () => base + (Date.now() - t0); }
const when = () => clock() + Math.round(S.day) * DAY + S.min * MIN;
const away = () => Math.abs(S.day) > .5 || Math.abs(S.min) > .75;
const CLEAR = { low: 0, mid: 0, high: 0, wind: [2, 1], windS: 3, snowfall: 0, vis: 120, wet: 0 };
let shown = { ...CLEAR, wind: [2, 1], aurora: 0, snow: null, first: true };

function layout() {
  const r = Math.min(devicePixelRatio || 1, desktop ? 1.5 : 2), w = innerWidth, h = innerHeight; const W = Math.round(w * r), H = Math.round(h * r); if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const a = w / h; S.fov = 10 + 33 * Math.pow(a, .82); S.dpp = S.fov / W; S.hor = V.hor != null ? V.hor : mix(.36, .34, smooth(.5, 1.4, a)); S.px = r; dirty = true;
}

let dirty = true, last = 0, lastText = 0, change = null, timer = 0;
function scene(ms, dt) {
  const sun = Astro.sun(ms, V.lat, V.lon), moon = Astro.moon(ms, V.lat, V.lon), L = window.Live ? Live.at(ms) : null, want = L ? L : CLEAR;
  const k = shown.first ? 1 : 1 - Math.exp(-dt / (S.held || S.back ? 350 : 1400)); let moving = false;
  for (const n of ['low', 'mid', 'high', 'windS', 'snowfall', 'wet']) { const v = mix(shown[n], want[n], k); if (Math.abs(v - want[n]) > .004) moving = true; shown[n] = Math.abs(v - want[n]) < .002 ? want[n] : v; }
  shown.vis = Math.exp(mix(Math.log(shown.vis), Math.log(want.vis), k)); shown.wind = want.wind; const aw = L && L.aurora ? 1 : 0; shown.aurora = mix(shown.aurora, aw, k); if (Math.abs(shown.aurora - aw) > .01) moving = true; else shown.aurora = aw;
  const d = doy(ms); let snow = snowUsual(d); if (L && L.snow != null) snow = L.snow > .03 ? Math.min(snow, -250) : L.snow > .005 ? Math.min(snow, 60) : Math.max(snow, 120); shown.snow = shown.snow == null ? snow : mix(shown.snow, snow, k);
  if (S.sh < E.shadows) { S.sh = shown.first || still.matches ? 1 : Math.min(1, S.sh + dt / 900); moving = true; }
  shown.first = false;
  return { moving, s: { ms, sun, moon, az: fixedAz != null ? fixedAz : sun.az + S.fov * .12, dpp: S.dpp, hor: S.hor, px: S.px, time: still.matches ? 40 : (performance.now() - S.t0) / 1000 + 40, weather: shown, snowline: shown.snow, green: greenUsual(d), fresh: L && L.fresh != null ? L.fresh : freshUsual(d), aurora: shown.aurora, shade: S.sh, seen: seenPart(sun), moonSeen: seenPart(moon) } };
}

/* ---------- the one line ---------- */
function days(a, b) { const f = x => { const p = new Intl.DateTimeFormat('en-CA', { timeZone: ZONE }).format(x); return Date.parse(p) / DAY; }; return Math.round(f(b) - f(a)); }
const midnight = ms => { const p = new Intl.DateTimeFormat('en-GB', { timeZone: ZONE, hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' }).format(ms).split(':'); return ms - (p[0] * 3600 + p[1] * 60 + +p[2]) * 1000 - ms % 1000; };
const dayCache = {}; function seenOn(t0) { if (t0 in dayCache) return dayCache[t0]; let a = null, b = null; for (let t = t0; t < t0 + DAY; t += MIN) if (over(t) > 0) { if (a === null) a = t; b = t; } return dayCache[t0] = a === null ? null : [a, b]; }
function returnDay(ms) { const d = doy(ms); if (d < 10 || d > 40) return null; const t0 = midnight(ms); return !seenOn(t0 - DAY) ? seenOn(t0) : null; }
function words(ms) {
  if (!change || change.t == null || change.t < ms || ms < change.from) { change = nextChange(ms); change.from = ms; }
  const t = fmtT.format(ms), c = change, off = !S.sweep && away() && days(clock(), ms) !== 0, r = returnDay(ms);
  const a = off ? (zh ? `${fmtD.format(ms)}，特罗姆瑟 ${t}。` : `${fmtD.format(ms)}, ${t} in Tromsø.`) : (zh ? `特罗姆瑟 ${t}。` : `${t} in Tromsø.`); let b = '';
  if (r) { const A = fmtT.format(r[0]), B = fmtT.format(r[1]); b = ms < r[0] ? (zh ? `太阳今天 ${A} 回来。` : `The sun comes back today, at ${A}.`) : ms <= r[1] ? (zh ? `太阳回来了，${B} 落山。` : `The sun is back, until ${B}.`) : (zh ? '太阳今天回来了。' : 'The sun came back today.'); }
  else if (c.t) { const n = days(ms, c.t), at = fmtT.format(c.t), on = fmtD.format(c.t);
    if (!c.up) b = n > 1 ? (zh ? `太阳 ${n} 天后回来。` : `The sun comes back in ${n} days.`) : n === 1 && returnDay(c.t) ? (zh ? '太阳明天回来。' : 'The sun comes back tomorrow.') : n === 1 ? (zh ? `太阳明天 ${at} 出来。` : `The sun comes up tomorrow at ${at}.`) : (zh ? `太阳 ${at} 出来。` : `The sun comes up at ${at}.`);
    else b = n > 1 ? (zh ? `太阳要到 ${on}才落山。` : `The sun does not set until ${on}.`) : (zh ? `太阳 ${at} 落山。` : `The sun goes behind the mountains at ${at}.`); }
  return a + (zh ? '' : ' ') + b;
}
function smallprint(ms) {
  const st = window.Live ? Live.state(ms) : 'none', lit = st === 'live' && Live.lit && Live.lit(ms), link = (t, u) => `<a href="${u}" target="_blank" rel="noopener">${t}</a>`;
  const om = link('Open-Meteo', 'https://open-meteo.com/'), no = link('NOAA', 'https://www.swpc.noaa.gov/products/aurora-30-minute-forecast');
  if (desktop) return { html: (st === 'live' ? (zh ? `天气预报来自 Open-Meteo${lit ? '，极光预报来自 NOAA' : ''}。` : `Weather forecast by Open-Meteo${lit ? ', northern lights forecast by NOAA' : ''}. `) : '') + (zh ? '地形和道路数据来自 Kartverket、Copernicus 和 OpenStreetMap。' : 'Terrain and road data from Kartverket, Copernicus and OpenStreetMap.'), st };
  const sky = st === 'live' ? (zh ? `照真实的地形${lit ? `、${om} 的天气预报和 ${no} 的极光预报` : `和 ${om} 的天气预报`}画的。` : `Drawn from the real terrain${lit ? `, the weather forecast by ${om} and the northern lights forecast by ${no}` : ` and the weather forecast by ${om}`}.`)
    : st === 'beyond' ? (zh ? '这一天没有天气预报，所以画成晴天。' : 'No weather forecast for this day, so the sky is drawn clear.') : (zh ? '现在拿不到天气预报，先画成晴天。' : 'No weather forecast at the moment, so the sky is drawn clear.');
  const how = taught ? '' : zh ? '左右拖动换时间，上下拖动换日期。' : ' Drag sideways to change the hour, up or down to change the day.';
  return { html: sky + how, st };
}
const mem = { get(k) { try { return localStorage.getItem('tromso.' + k); } catch (e) { return null; } }, set(k, v) { try { localStorage.setItem('tromso.' + k, v); } catch (e) { } } };
let taught = !!mem.get('hand');
const tone = (el, on) => { /* light or dark letters, by the picture under them */ const b = on.getBoundingClientRect(), r = S.px, W = Math.max(8, Math.min(Math.round(b.width * r), 700)), y = E.under(Math.round(b.left * r), Math.round((innerHeight - b.bottom) * r), W, Math.max(2, Math.round(b.height * r))), was = el.dataset.tone, t = was === 'ink' ? (y < .50 ? 'light' : 'ink') : (y > .60 ? 'ink' : 'light'); if (t !== was) el.dataset.tone = t; };
function text(ms) {
  const w = words(ms); if (line.textContent !== w) line.textContent = w; const p = smallprint(ms); if (note.dataset.h !== p.html) { note.dataset.h = p.html; note.innerHTML = p.html; } note.classList.toggle('stay', p.st === 'none' && !desktop);
  tone(words_, line); if (!desktop) tone(tools, tools);
}

/* ---------- frames: only as many as the sky needs ---------- */
function rate(s) { if (S.held || S.back || S.vD || S.vM) return 60; if (still.matches) return 0; const w = shown; if (s.moving) return 24; if (w.snowfall > 0) return desktop ? 20 : 30; const night = s.s.sun.el < -5.5; if (night && shown.aurora > 0 && window.Live && Live.strong()) return desktop ? 8 : 15; if (w.low + w.mid + w.high > .05) return 4; return 0; }
function frame(now) {
  timer = 0; const dt = Math.min(200, now - (last || now)); last = now;
  if (S.back) { const k = clamp((now - S.back.t) / S.back.dur, 0, 1), e = S.sweep ? k * k * k * (k * (k * 6 - 15) + 10) : 1 - Math.pow(1 - k, 3.2); S.day = S.back.d * (1 - e); S.min = S.back.m * (1 - e); if (k >= 1) { S.back = null; S.sweep = false; S.day = S.min = 0; change = null; } }
  else if (!S.held && (S.vD || S.vM)) { S.min += S.vM * dt; S.day += S.vD * dt; const f = Math.exp(-dt / 320); S.vM *= f; S.vD *= f; if (Math.abs(S.vM) < .004) S.vM = 0; if (Math.abs(S.vD) < .0004) { S.vD = 0; S.day = Math.round(S.day); } }
  else if (!S.held && away() && performance.now() - S.touched > 90000 && !document.hidden) home();
  const ms = when(), s = scene(ms, dt), all = E.covers(s.s.az, S.fov); if (!all) E.parts(s.s.az, S.fov).forEach(get); // a part of the horizon is still on its way: the last picture stays
  if (all) { E.draw(s.s); if (now - lastText > (S.held || S.back ? 60 : 400) || dirty) { lastText = now; text(ms); } dirty = false; }
  if (window.__shot) return; const f = rate(s); if (f >= 60) timer = requestAnimationFrame(frame); else { const wait = f ? 1000 / f : away() ? 1000 : 20000 - 0; clearTimeout(later); later = setTimeout(() => { timer = requestAnimationFrame(frame); }, wait); }
}
/* the light that passed while nobody looked: once, on the first look after some hours, the window turns through it */
function missed() {
  const now = clock(), was = +mem.get('seen') || 0, gap = now - was; mem.set('seen', now); if (!was || base || still.matches || S.held || S.back || away() || gap < 4 * 36e5) return; const from = Math.max(was, now - 18 * 36e5); let top = -90; for (let t = from; t < now; t += 15 * MIN) top = Math.max(top, Astro.sun(t, V.lat, V.lon).el);
  if (top < -7 || top < Astro.sun(now, V.lat, V.lon).el + 2) return; sweep(from);
}
function sweep(from) { const m = (from - clock()) / MIN; S.sweep = true; S.day = 0; S.min = m; change = null; S.back = { d: 0, m, t: performance.now() + 700, dur: 9000 }; wake(); }
setInterval(() => { if (!document.hidden && !S.asleep) mem.set('seen', clock()); }, MIN);
let later = 0; function wake() { clearTimeout(later); if (!timer) timer = requestAnimationFrame(frame); }
function home() { S.vD = S.vM = 0; if (!away()) return; let m = S.min % 1440; if (m > 720) m -= 1440; if (m < -720) m += 1440; S.day += Math.round((S.min - m) / 1440); S.min = m; const far = Math.abs(S.day) + Math.abs(S.min) / 60; S.back = { d: S.day, m: S.min, t: performance.now(), dur: still.matches ? 1 : clamp(500 + 260 * Math.log2(1 + far), 600, 2600) }; wake(); }

let ht = 0, rt = 0; function hint() { note.classList.add('on'); root.classList.remove('rest'); clearTimeout(ht); clearTimeout(rt); ht = setTimeout(() => note.classList.remove('on'), saver ? 9000 : 5500); rt = setTimeout(() => { if (!about.open) root.classList.add('rest'); }, 3500); }
/* ---------- the hand: sideways turns the window and the hour with it, up and down moves the date ---------- */
if (!desktop && E) {
  let id = null, x = 0, y = 0, axis = null, tx = 0, ty = 0, tl = 0; const degPerCss = () => S.fov / innerWidth;
  const turn = dx => -dx * degPerCss() / 360 * 1440 * (fixedAz != null ? 2 : 1), dayOf = dy => -dy * .22;
  canvas.addEventListener('pointerdown', e => { if (e.button) return; id = e.pointerId; canvas.setPointerCapture(id); x = tx = e.clientX; y = ty = e.clientY; tl = performance.now(); axis = null; S.held = true; S.back = null; S.sweep = false; S.vD = S.vM = 0; root.classList.add('held'); wake(); });
  canvas.addEventListener('pointermove', e => { if (e.pointerId !== id) return; const dx = e.clientX - x, dy = e.clientY - y; if (!axis) { if (Math.hypot(dx, dy) < 5) return; axis = Math.abs(dx) >= Math.abs(dy) ? 'x' : 'y'; x = e.clientX; y = e.clientY; return; }
    const now = performance.now(), dt = Math.max(1, now - tl); if (axis === 'x') { const m = turn(dx); S.min += m; S.vM = mix(S.vM, m / dt, .35); } else { const d = dayOf(dy); S.day += d; S.vD = mix(S.vD, d / dt, .35); } x = e.clientX; y = e.clientY; tl = now; S.touched = now; wake(); });
  const up = e => { if (e.pointerId !== id) return; id = null; S.held = false; root.classList.remove('held'); if (performance.now() - tl > 90 || still.matches) S.vD = S.vM = 0; if (!S.vD) S.day = Math.round(S.day); S.vM = clamp(S.vM, -3, 3); S.vD = clamp(S.vD, -.35, .35); S.touched = performance.now(); if (axis && !taught) { taught = true; mem.set('hand', 1); } wake(); };
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up); canvas.addEventListener('dblclick', home);
  let wt = 0; addEventListener('wheel', e => { if (about.open) return; e.preventDefault(); if (e.ctrlKey) return; S.back = null; S.sweep = false; const u = e.deltaMode ? 16 : 1; if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) S.min += -turn(e.deltaX * u); else S.day += e.deltaY * u * .12; S.touched = performance.now(); hint(); S.held = true; clearTimeout(wt); wt = setTimeout(() => { S.held = false; S.day = Math.round(S.day); wake(); }, 140); wake(); }, { passive: false });
  addEventListener('keydown', e => { if (e.metaKey || e.ctrlKey || e.altKey || about.open) return; const k = e.key, f = e.shiftKey ? 6 : 1; if (k === 'ArrowRight') S.min += 10 * f; else if (k === 'ArrowLeft') S.min -= 10 * f; else if (k === 'ArrowUp') S.day += e.shiftKey ? 7 : 1; else if (k === 'ArrowDown') S.day -= e.shiftKey ? 7 : 1; else if (k === 'Escape' || k === 'Home') { home(); return; } else if (k === 'f' || k === 'F') { if (canWhole) turnWhole(); return; } else return; e.preventDefault(); S.back = null; S.sweep = false; S.day = Math.round(S.day); S.touched = performance.now(); hint(); wake(); setTimeout(() => { lastText = 0; wake(); }, 80); });
  addEventListener('pointermove', hint); addEventListener('pointerdown', hint);
}
/* ---------- full screen, the details, and a screen that stays awake while the window fills it ---------- */
const alone = navigator.standalone === true || matchMedia('(display-mode: standalone), (display-mode: fullscreen)').matches && !document.fullscreenElement, whole = document.getElementById('whole'), info = document.getElementById('info'), shut = document.getElementById('shut');
const canWhole = !desktop && !alone && !!(document.fullscreenEnabled || document.webkitFullscreenEnabled), isWhole = () => !!(document.fullscreenElement || document.webkitFullscreenElement);
const turnWhole = () => { const r = isWhole() ? (document.exitFullscreen || document.webkitExitFullscreen).call(document) : (root.requestFullscreen || root.webkitRequestFullscreen).call(root, { navigationUI: 'hide' }); if (r && r.catch) r.catch(() => { }); };
const name = (b, t) => { b.setAttribute('aria-label', t); b.title = t; };
named = () => { const w = isWhole(); name(info, zh ? '打开说明' : 'About this view'); name(shut, zh ? '关闭说明' : 'Close'); dirty = true; wake(); root.classList.toggle('whole', w || alone); name(whole, w ? (zh ? '退出全屏' : 'Leave full screen') : (zh ? '全屏' : 'Full screen')); hint(); lock(); };
let kept = null, asked = false; async function lock() { const want = () => !desktop && !document.hidden && (isWhole() || alone); if (!navigator.wakeLock || asked) return; if (want() && !kept) { asked = true; try { kept = await navigator.wakeLock.request('screen'); kept.addEventListener('release', () => { kept = null; }); } catch (e) { } asked = false; } if (!want() && kept) kept.release(); }
root.classList.toggle('has-whole', canWhole); root.classList.toggle('alone', alone); root.classList.toggle('is-ios', /iPhone|iPad|iPod/.test(navigator.userAgent) || /Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1); whole.hidden = !canWhole;
whole.addEventListener('click', turnWhole); info.addEventListener('click', () => { about.showModal(); about.querySelector('.text').scrollTop = 0; }); shut.addEventListener('click', () => about.close()); about.addEventListener('click', e => { if (e.target === about) about.close(); }); about.addEventListener('close', () => { S.touched = performance.now(); hint(); });
document.addEventListener('onfullscreenchange' in document ? 'fullscreenchange' : 'webkitfullscreenchange', named);
canvas.addEventListener('webglcontextlost', e => e.preventDefault()); canvas.addEventListener('webglcontextrestored', () => location.reload()); // phones take the picture's memory away in the background

addEventListener('resize', () => { layout(); wake(); }); document.addEventListener('visibilitychange', () => { lock(); if (!document.hidden) { last = 0; missed(); wake(); } else mem.set('seen', clock()); }); still.addEventListener('change', wake);
window.Tromso = { S, home, wake, when, words, over, ridge, nextChange, engine: E, scene, sweep, sleep() { if (S.asleep) return; S.asleep = true; mem.set('seen', clock()); clearTimeout(later); cancelAnimationFrame(timer); timer = 1; }, resume() { if (!S.asleep) return; S.asleep = false; timer = 0; last = 0; missed(); wake(); },
  shot(o) { window.__shot = true; S.day = S.min = 0; S.sh = o.shade ?? E.shadows; clock = () => o.ms; if (o.live !== undefined) window.Live = o.live; shown.first = true; shown.snow = null; change = null; layout(); const s = scene(o.ms, 0); if (o.time) s.s.time = o.time; if (o.az != null) s.s.az = o.az; E.draw(s.s); delete words_.dataset.tone; delete tools.dataset.tone; text(o.ms); return { line: line.textContent, sun: s.s.sun, moon: s.s.moon, exposure: E.exposure, tone: words_.dataset.tone }; } };
/* ---------- the data: first the part of the horizon that is on screen, then the shadows and the rest ---------- */
const file = n => new Promise((ok, no) => { const e = document.createElement('script'); e.src = `data/view-${n}.js`; e.onload = ok; e.onerror = () => { e.remove(); no(new Error(n)); }; document.head.append(e); });
const again = async (n, k = 0) => { try { await file(n); } catch (e) { if (k > 7) throw e; await new Promise(r => setTimeout(r, 1000 * 2 ** Math.min(k, 5))); await again(n, k + 1); } };
const got = {}, get = n => got[n] ??= again(n).then(() => n === 's' ? E.addShadows() : E.addPart(n)).then(() => { dirty = true; wake(); });
async function start() {
  layout(); await E.load(); const sun = Astro.sun(when(), V.lat, V.lon), az = fixedAz != null ? fixedAz : sun.az + S.fov * .12, first = E.parts(az, S.fov); await Promise.all(first.map(get));
  document.body.classList.add('ready'); if (window.Live && Live.start) Live.start(() => { dirty = true; wake(); }); named(); wake(); setTimeout(missed, 1800);
  const rest = [...first, first[0] + 1, first[0] + 3, first[0] + 2].map(k => k % V.tiles).filter((k, i, l) => l.indexOf(k) === i && !first.includes(k)); for (const n of sun.el > -3 ? ['s', ...rest] : [...rest, 's']) await get(n);
}
if (E) Tromso.all = start();
})();
