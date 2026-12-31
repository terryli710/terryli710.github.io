// The guided tour, in simplified Chinese and in English: one paper large on the left, a few words beside it, one button to go on. It lies over the page and hands over to it at the end.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id), P = window.papers, { S, forms, moneyLine, svg } = window.signs, { crop } = window.page;
  const box = $('tour'), stage = $('t-stage'), marks = $('t-marks'), calm = matchMedia('(prefers-reduced-motion:reduce)');
  const el = (tag, props = {}, html) => { const e = Object.assign(document.createElement(tag), props); if (html !== undefined) e.innerHTML = html; return e; };
  const tightEn = () => lang === 'en' && innerHeight <= 800;        // a phone and English: less room for the pieces cut out of the paper
  const small = () => box.clientWidth <= 820 || innerHeight > innerWidth && box.clientWidth <= 1040;
  let T, W, lang, STOPS;                                          // the words in the language of the page; the stops = pictures (tourStops) and words together
  function speak() {
    lang = window.tourWords[window.page.lang()] ? window.page.lang() : 'zh'; T = window.tourWords[lang]; W = window.words[lang];
    STOPS = window.tourStops.map((s, i) => ({ ...s, ...T.stops[i] }));
    $('t-prev').textContent = T.prev; $('t-next').textContent = STOPS[0].next; $('t-skip').textContent = T.skip; $('t-source').textContent = T.source; $('t-num').setAttribute('aria-label', T.num); $('t-unit').textContent = W.hk; $('guide').textContent = T.guide;
    $('t-lang').textContent = T.other[1]; $('t-lang').lang = T.other[0] === 'zh' ? 'zh-Hans' : T.other[0];
  }
  speak();
  let at = 0, told = false, typed = false, w = 0, h = 0, cam = null, want = null, raf = 0, last = 0, open = -1, own = '';
  const seen = STOPS.map((s) => new Set(s.known || (s.open === undefined ? [] : [s.open])));

  // ---------- the papers and the camera: s = screen pixels per picture pixel, x and y = the point in the middle ----------
  const sheets = {};
  function sheet(key) {
    if (!key || sheets[key]) return sheets[key];
    const p = P[key], im = el('img', { src: p.img, width: p.w, height: p.h, alt: '', draggable: false });
    stage.insertBefore(im, marks); return (sheets[key] = im);
  }
  const paper = () => P[STOPS[at].paper];
  function aim(stop) {
    const p = P[stop.paper], b = small() && stop.small || stop.box, whole = b[2] === p.w && b[3] === p.h;
    let s = Math.min(w / b[2], h / b[3]);
    if (whole) { const c = Math.max(w / p.w, h / p.h); s = c / s < 1.15 ? c : s * .95; }      // fill the stage when little is lost, else leave a margin
    return aside(hold({ s, x: b[0] + b[2] / 2, y: b[1] + b[3] / 2 }, p), stop, p);
  }
  function hold(c, p) {                                          // the paper never leaves the stage
    const mid = (v, size, view) => view >= size ? size / 2 : Math.max(view / 2, Math.min(size - view / 2, v));
    return { s: c.s, x: mid(c.x, p.w, w / c.s), y: mid(c.y, p.h, h / c.s) };
  }
  // on the personal site a link home stands in the top left corner of the picture: the amounts move right or down for it, and get smaller only when there is no other way
  function aside(c, stop, p) {
    const a = $('way-home'); if (!a) return c;
    const r = a.getBoundingClientRect(), q = stage.getBoundingClientRect(), kx = r.right - q.left + 4, ky = r.bottom - q.top + 4;
    const at = (b, v) => [(b[0] - v.x) * v.s + w / 2, (b[1] - v.y) * v.s + h / 2, b[2] * v.s, b[3] * v.s], within = (v) => (b) => { const [x, y, bw, bh] = at(b, v); return x >= 0 && y >= 0 && x + bw <= w && y + bh <= h; };
    const tags = (stop.lines === 'all' ? p.lines : (stop.lines || []).map((i) => p.lines[i])).map((l) => [l.box, l.under ? 0 : 21]);      // 21 high and up to 66 wide: the small figure above an open amount
    const all = tags.concat((stop.frames || []).map((i) => [p.lines[i].box, 0]), stop.sum ? [[p.sum, 0]] : []).filter(([b]) => within(c)(b));
    const free = (v) => all.every(([b, up]) => { const [x, y, bw] = at(b, v); return within(v)(b) && (x >= kx || y >= ky) && (!up || x - Math.max(0, 66 - bw) / 2 >= kx || y - up >= ky); });
    for (let z = 1; z > .7; z -= .04) for (let d = 0; d <= 100; d += 5) for (const [dx, dy] of [[d, 0], [0, d], [d, d]]) { const s = c.s * z, v = hold({ s, x: c.x - dx / s, y: c.y - dy / s }, p); if (free(v)) return v; }
    return c;
  }
  const least = () => Math.min(aim(STOPS[at]).s, Math.min(w / paper().w, h / paper().h) * .95), most = () => Math.max(aim(STOPS[at]).s * 1.6, 2.4);
  function put() {
    const p = paper(); if (!p) return;
    const X = (x) => (x - cam.x) * cam.s + w / 2, Y = (y) => (y - cam.y) * cam.s + h / 2;
    sheets[STOPS[at].paper].style.transform = `translate(${X(0)}px,${Y(0)}px) scale(${cam.s})`;
    for (const m of marks.children) {
      const [x, y, bw, bh] = m.at; m.style.transform = `translate(${X(x)}px,${Y(y)}px)`;
      if (bw) { m.style.width = bw * cam.s + 'px'; m.style.height = bh * cam.s + 'px'; } else m.style.fontSize = Math.max(17, Math.min(64, 46 * cam.s)) + 'px';
    }
  }
  function frame(t) {
    const dt = Math.min(50, t - (last || t)); last = t;
    const k = 1 - Math.exp(-dt / 210), far = Math.hypot(want.x - cam.x, want.y - cam.y) * cam.s + Math.abs(Math.log(want.s / cam.s)) * 400;
    if (far < .4) { cam = { ...want }; raf = last = 0; put(); stage.classList.remove('moving'); return; }
    const s = cam.s * Math.pow(want.s / cam.s, k), q = Math.abs(1 / want.s - 1 / cam.s) > 1e-6 ? (1 / s - 1 / cam.s) / (1 / want.s - 1 / cam.s) : k, m = Math.min(1, Math.max(k * .6, q));
    cam = { s, x: cam.x + (want.x - cam.x) * m, y: cam.y + (want.y - cam.y) * m }; put(); raf = requestAnimationFrame(frame);
  }
  function move(c, now) {
    want = hold(c, paper());
    if (now || calm.matches || !cam) { cancelAnimationFrame(raf); raf = last = 0; cam = { ...want }; stage.classList.remove('moving'); put(); } else if (!raf) { stage.classList.add('moving'); raf = requestAnimationFrame(frame); }
  }

  // ---------- what stands on the picture ----------
  const list = () => { const s = STOPS[at]; return s.lines === 'all' ? paper().lines.map((l, i) => i) : s.lines || []; };
  const short = (l) => /\?/.test(l.v) ? l.v : String(Number(l.v)) + (l.alt ? ' ?' : '');
  function mark() {
    const s = STOPS[at], p = paper(); marks.innerHTML = ''; if (!p) return;
    const add = (e, a) => { e.at = a; marks.append(e); return e; };
    marks.className = p.dark ? 'dark' : '';
    if (s.digits && told) s.digits.forEach((i) => p.lines[i].at.forEach((a) => add(el('b', {}, a[2]), [a[0], a[1]])));
    (s.frames || []).forEach((i) => add(el('span', { className: 'frame' }), p.lines[i].box));
    if (s.sum) add(el('span', { className: 'frame on' }), p.sum);
    list().forEach((i) => {
      const l = p.lines[i], b = add(el('button', { type: 'button' }), l.box), known = seen[at].has(i);
      b.setAttribute('aria-pressed', i === open); b.setAttribute('aria-label', name(l) + (known ? T.comma + short(l) : ''));
      if (known) b.append(el('i', { className: l.under ? 'under' : '' }, short(l))); if (l.tag && known) b.firstChild.style.marginLeft = l.tag * 1.2 + 'px';
      b.addEventListener('click', () => pick(i)); b.addEventListener('focus', () => { if (b.matches(':focus-visible')) show1(l); });
    });
    if (cam && sheets[s.paper]) put();
  }
  const name = (l) => l[lang] || (l.formal ? T.tax : W.tax[l.id]);
  function show1(l) {                                            // brings a line into the stage when it is outside
    const [x, y, bw, bh] = l.box, c = want || cam, X = (v) => (v - c.x) * c.s + w / 2, Y = (v) => (v - c.y) * c.s + h / 2;
    if (X(x) < 0 || Y(y) < 0 || X(x + bw) > w || Y(y + bh) > h) move({ s: c.s, x: x + bw / 2, y: y + bh / 2 });
  }
  function pick(i) {
    const had = document.activeElement && marks.contains(document.activeElement);
    const s = STOPS[at], near = s.small && aim({ ...s, box: s.small });
    open = i; seen[at].add(i); mark(); $('t-cuts').hidden = true; line(); $('t-side').scrollTop = 1e4;
    if (near && near.s > cam.s * 1.15) move(near);                 // the whole paper first, then close enough to see the ink
    if (had) marks.querySelector('[aria-pressed=true]').focus({ preventScroll: true });
  }
  function line() {                                              // the open amount: the ink enlarged, a figure over each sign, what it was for
    const out = $('t-line'), s = STOPS[at]; out.innerHTML = ''; if (open < 0 || s.quiet) return;
    const p = paper(), l = p.lines[open], unit = s.paper === 'tax' ? (l.id === 'levy' ? W.mace : W.taels) : W.hk, tight = small();
    if (l.at) {
      const z = l.zoom || l.box, c = crop(s.paper, z, !tight ? 150 : tightEn() ? 58 : p.wide ? 64 : 70, tight ? 180 : Math.min(340, $('t-say').clientWidth)), strip = el('div', { className: 't-strip' });
      l.at.forEach((a) => { const n = el('i', {}, a[1]); n.style.left = (a[0] - z[0]) * c.scale + 'px'; strip.append(n); });
      strip.append(c); out.append(strip); out.className = p.wide && !tight ? 'wide' : '';
    } else out.className = 'wide';
    const v = l.total ? T.total : l.v + (l.alt ? ` <small>${W.or}</small> ${l.alt}` : '') + ` <small>${unit}</small>`;
    out.append(el('div', {}, `<p>${name(l)}</p><p class="t-sum">${v}</p>`));
    if (s.notes && s.notes[open]) out.append(el('p', { className: 't-note' }, s.notes[open]));
  }

  // ---------- one's own price, stroke by stroke ----------
  let id = 0;
  function centre(p) {                                           // the middle line of a stroke, the same curve as in signs.js
    const g = (i) => p[Math.max(0, Math.min(p.length - 1, i))], f = (a) => a.map((v) => v.toFixed(1)).join(' ');
    return 'M' + f(p[0]) + p.slice(1).map((q, i) => { const a = g(i - 1), b = g(i), d = g(i + 2); return 'C' + [[b[0] + (q[0] - a[0]) / 6, b[1] + (q[1] - a[1]) / 6], [q[0] - (d[0] - b[0]) / 6, q[1] - (d[1] - b[1]) / 6], q].map(f).join(' '); }).join('');
  }
  function write() {
    const out = $('t-own'), num = $('t-num'), v = Number(num.value.replace(/[,，\s]/g, '')), m = num.value.trim() && isFinite(v) ? moneyLine(v) : null;
    const key = m ? m.digits.join() + m.below.join() : ''; if (key === own && out.innerHTML) return; own = key;
    $('t-bad').textContent = m ? '' : W.range; out.style.setProperty('--n', m ? Math.max(2, m.digits.length) : 2);
    if (!m) { out.innerHTML = ''; return; }
    const keys = [...forms(m.digits), ...m.below], long = (st) => Math.max(.16, st[0].length * .055), fast = Math.min(1, 1.7 / keys.flatMap((k) => S[k]).reduce((q, st) => q + long(st) + .05, 0));
    let t = 0; const draw = (k) => {                              // each stroke appears along its middle line, one after the other
      let n = 0; const ids = [], masks = S[k].map((st) => { ids.push('t-m' + id++); const x = `<mask id="${ids[ids.length - 1]}" maskUnits="userSpaceOnUse" x="-20" y="-20" width="140" height="140"><path pathLength="1" d="${centre(st[0])}" style="animation-delay:${t.toFixed(2)}s;animation-duration:${(long(st) * fast).toFixed(2)}s"/></mask>`; t += (long(st) + .05) * fast; return x; }).join('');
      return svg(k).replace(/<path d=/g, () => `<path mask="url(#${ids[n++]})" d=`).replace('>', '>' + masks);
    };
    out.innerHTML = `<div class="up">${forms(m.digits).map(draw).join('')}</div><div class="dn">${m.below.map(draw).join('')}</div>`;
    out.setAttribute('aria-label', T.written(num.value));
  }

  // ---------- the stops ----------
  function side() {
    const s = STOPS[at], asked = s.ask && !told;
    $('t-at').textContent = `${at + 1} / ${STOPS.length}`;
    $('t-say').innerHTML = (s.big && told ? `<p class="t-big">${s.big[0]} <small>${s.big[1]}</small></p>` : '') + (asked ? s.q : s.say).map((x) => `<p>${x}</p>`).join('');
    const cuts = $('t-cuts'); cuts.innerHTML = ''; cuts.hidden = false;
    const many = asked ? [] : s.cuts || [], tall = Math.min(!small() ? 140 : tightEn() ? 58 : 70, (cuts.parentNode.clientWidth - 2 * 46 - 24 * many.length) / many.reduce((a, c) => a + c[1][2] / c[1][3], 0));   // all the cut-out signs in one row
    many.forEach(([p, b, k, v]) => { const f = el('figure'); f.append(crop(p, b, tall), el('figcaption', {}, (k ? svg(k) : '') + (v ? `<b>${v}</b>` : `<b class="word">${s.cut}</b>`))); cuts.append(f); });
    $('t-links').innerHTML = s.links ? `<p>${T.more}</p>` + s.links.map(([k, x]) => `<button type="button" data-to="${k}">${x}</button>`).join('') : '';
    $('t-prev').hidden = !at; $('t-next').textContent = asked ? s.ask : s.next || T.all;
    $('t-source').hidden = !s.paper; $('t-source').setAttribute('aria-expanded', 'false'); $('t-credit').hidden = true;
    $('t-credit').innerHTML = s.paper ? (s.paper === 'letter' ? W.letterCredit + T.copy : W[s.paper].c) : '';
    line();
  }
  function show(k, now) {
    const old = STOPS[at].paper; at = k; told = false; const s = STOPS[k]; open = s.open === undefined ? -1 : s.open;
    box.classList.toggle('own', !!s.own); stage.setAttribute('aria-label', s.alt || '');
    sheet(s.paper); if (STOPS[k + 1]) sheet(STOPS[k + 1].paper);
    for (const q in sheets) sheets[q].classList.toggle('on', q === s.paper);
    side(); mark();
    if (s.paper) move(aim(s), now || old !== s.paper); else { cancelAnimationFrame(raf); raf = 0; if (!typed) $('t-num').value = s.own; $('t-own').innerHTML = ''; write(); }
    $('t-side').scrollTop = 0; $('t-say').focus({ preventScroll: true });
  }
  function on() {
    const s = STOPS[at];
    if (s.ask && !told) { told = true; side(); mark(); return; }
    if (at < STOPS.length - 1) show(at + 1); else close('h2');
  }
  function size() { const r = stage.getBoundingClientRect(); w = r.width; h = r.height; if (paper()) { side(); move(aim(STOPS[at]), true); } }
  const page = [document.querySelector('main'), document.querySelector('header')];
  function start() { box.hidden = false; box.classList.remove('out'); page.forEach((e) => { e.inert = true; }); at = 0; const r = stage.getBoundingClientRect(); w = r.width; h = r.height; show(0, true); }
  function close(to) {
    page.forEach((e) => { e.inert = false; }); box.classList.add('out'); cancelAnimationFrame(raf); raf = 0; setTimeout(() => { box.hidden = true; }, calm.matches ? 0 : 300);
    const t = { rent: document.querySelector('[data-paper=rent]'), notes: document.querySelector('details') }[to] || $(to); if (!t) return;
    if (to === 'notes') t.open = true; t.scrollIntoView({ block: 'start', behavior: 'instant' }); const f = t.querySelector('summary') || t; if (!f.matches('summary')) f.tabIndex = -1; f.focus({ preventScroll: true });
  }

  // ---------- hands ----------
  const down = new Map(); let from = null, moved = false;
  const pos = (e) => { const r = stage.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const zoom = (f, x, y, base) => { const c = base || cam, s = Math.max(least(), Math.min(most(), c.s * f)), px = c.x + (x - w / 2) / c.s, py = c.y + (y - h / 2) / c.s; move({ s, x: px - (x - w / 2) / s, y: py - (y - h / 2) / s }, true); };
  const hit = (x, y) => { let best = -1, d = 22; if (paper()) list().forEach((i) => { const [bx, by, bw, bh] = paper().lines[i].box, X = (bx - cam.x) * cam.s + w / 2, Y = (by - cam.y) * cam.s + h / 2, dx = Math.max(X - x, 0, x - X - bw * cam.s), dy = Math.max(Y - y, 0, y - Y - bh * cam.s), q = Math.hypot(dx, dy) + (dx || dy ? 1 : Math.hypot(X + bw * cam.s / 2 - x, Y + bh * cam.s / 2 - y) / 1e4); if (q < d) { d = q; best = i; } }); return best; };
  const grab = () => { const q = [...down.values()]; from = { cam: { ...cam }, q, mid: [q.reduce((a, b) => a + b[0], 0) / q.length, q.reduce((a, b) => a + b[1], 0) / q.length] }; };
  stage.addEventListener('pointerdown', (e) => { if (!paper() || e.button) return; if (raf) { cancelAnimationFrame(raf); raf = last = 0; stage.classList.remove('moving'); } if (!down.size) moved = false; down.set(e.pointerId, pos(e)); stage.setPointerCapture(e.pointerId); grab(); });
  stage.addEventListener('pointermove', (e) => {
    if (!paper()) return;
    if (!down.has(e.pointerId)) { if (e.pointerType === 'mouse') stage.style.cursor = hit(...pos(e)) >= 0 || STOPS[at].ask && !told ? 'pointer' : ''; return; }
    down.set(e.pointerId, pos(e)); const q = [...down.values()], mid = [q.reduce((a, b) => a + b[0], 0) / q.length, q.reduce((a, b) => a + b[1], 0) / q.length], dx = mid[0] - from.mid[0], dy = mid[1] - from.mid[1];
    if (!moved && q.length < 2 && Math.hypot(dx, dy) < 8) return; moved = true;
    const f = q.length > 1 ? Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]) / Math.max(1, Math.hypot(from.q[0][0] - from.q[1][0], from.q[0][1] - from.q[1][1])) : 1, c = from.cam;
    zoom(f, ...mid, { s: c.s, x: c.x - dx / c.s, y: c.y - dy / c.s });
  });
  const up = (e) => { if (!down.has(e.pointerId)) return; const [x, y] = pos(e); down.delete(e.pointerId); if (down.size) { grab(); return; } if (moved || e.type === 'pointercancel') return; if (STOPS[at].ask && !told) { on(); return; } const i = hit(x, y); if (i >= 0) pick(i); };
  stage.addEventListener('pointerup', up); stage.addEventListener('pointercancel', up);
  stage.addEventListener('wheel', (e) => { if (!paper()) return; e.preventDefault(); if (raf) { cancelAnimationFrame(raf); raf = last = 0; stage.classList.remove('moving'); } zoom(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * (e.ctrlKey ? .01 : .004)), ...pos(e)); }, { passive: false });

  $('t-next').addEventListener('click', on); $('t-prev').addEventListener('click', () => show(at - 1)); $('t-skip').addEventListener('click', () => close()); $('t-num').addEventListener('input', () => { typed = true; write(); });
  $('t-lang').addEventListener('click', () => window.page.speak(T.other[0]));
  $('guide').addEventListener('click', start); $('t-links').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) close(b.dataset.to); });
  $('t-source').addEventListener('click', () => { const c = $('t-credit'); c.hidden = !c.hidden; $('t-source').setAttribute('aria-expanded', !c.hidden); });
  addEventListener('keydown', (e) => {
    if (box.hidden || e.metaKey || e.ctrlKey || e.altKey) return; const typing = e.target.id === 't-num';
    if (e.key === 'Escape') close(); else if (typing && e.key === 'Enter') e.target.blur();
    else if (!typing && (e.key === 'ArrowRight' || e.key === 'PageDown')) { e.preventDefault(); on(); } else if (!typing && (e.key === 'ArrowLeft' || e.key === 'PageUp') && at) { e.preventDefault(); show(at - 1); }
  });
  for (const e of ['resize', 'way-home']) addEventListener(e, () => { if (!box.hidden) size(); });
  window.tour = { start, close, show, stops: () => STOPS, state: () => ({ at, lang, told, open, cam, still: !raf, w, h, seen: [...seen[at]] }) };
  // another language: the same stop, the same amount open; the paper stays where it is, but on a phone its place has another height
  window.page.said(() => { speak(); if (box.hidden) return; const s = STOPS[at]; stage.setAttribute('aria-label', s.alt || ''); side(); mark(); if (stage.clientWidth !== Math.round(w) || stage.clientHeight !== Math.round(h)) size(); if (s.own) { own = ''; if (!typed) $('t-num').value = s.own; write(); } });
  // an address that ends in #s5 opens the fifth stop, #en-s5 the same in English, #en the tour in English
  const named = () => {
    const m = /^#(?:(en|zh)(?:-|$))?(?:s(\d))?$/.exec(location.hash); if (!m) return; if (m[1] && m[1] !== window.page.lang()) window.page.speak(m[1], true);
    if (m[2] && !STOPS[m[2] - 1]) return; if (box.hidden) start(); if (m[2]) show(m[2] - 1, true);
  };
  addEventListener('hashchange', named);
  // opens by itself in simplified Chinese and in English; when a new version reloads the page, the visitor keeps the place
  const hot = window.claude && window.claude.hot, boot = (d) => { if (new URLSearchParams(location.search).get('tour') === '0' || d && d.shut) return; if (d && d.lang && d.lang !== window.page.lang()) window.page.speak(d.lang, true); if (d && d.price) { $('t-num').value = d.price; typed = true; } if (window.tourWords[window.page.lang()]) start(); if (d && STOPS[d.at]) show(d.at, true); else named(); };
  if (hot && hot.snapshot) hot.snapshot(() => ({ at, lang: window.page.lang(), shut: box.hidden, price: typed ? $('t-num').value : '' }));
  if (hot && hot.ready) hot.ready(boot); else boot(hot && hot.data);
})();
