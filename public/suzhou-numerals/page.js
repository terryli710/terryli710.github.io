(function () {
  'use strict';
  const $ = (q, r = document) => r.querySelector(q), $$ = (q, r = document) => [...r.querySelectorAll(q)];
  const el = (tag, props = {}, html) => { const e = Object.assign(document.createElement(tag), props); if (html !== undefined) e.innerHTML = html; return e; };
  const { svg, forms, moneyLine } = window.signs, papers = window.papers;
  let lang = 'en';
  try { lang = localStorage.getItem('money-line') || ''; } catch (e) { lang = ''; }
  try { if (!lang) lang = localStorage.getItem('ink-lang') || ''; } catch (e) { /* private window */ }      // the language chosen on the personal site
  const asked = new URLSearchParams(location.search).get('lang');
  if (window.words[asked]) lang = asked;
  // Otherwise the first language of the browser that the page has. Traditional: Hant, or Taiwan, Hong Kong, Macau with no script named.
  const fits = (l) => /^en/i.test(l) ? 'en' : !/^(zh|yue)/i.test(l) ? '' : /hans/i.test(l) ? 'zh' : /hant|-(tw|hk|mo)$|^yue/i.test(l) ? 'hant' : 'zh';
  if (!window.words[lang]) lang = document.documentElement.dataset.start || (navigator.languages || [navigator.language || '']).map(fits).find(Boolean) || 'en';
  let W = window.words[lang];
  const redraw = [];                                            // run again when the language changes

  // ---------- a money line drawn by brush ----------
  const shown = (c) => (W.below && W.below[c]) || c;
  function lineHTML(digits, below, redIndex) {
    const f = forms(digits);
    return `<span class="up">${f.map(svg).join('')}</span><span class="dn">${below.map((c, i) => i === redIndex ? `<b>${shown(c)}</b>` : `<span>${shown(c)}</span>`).join('')}</span>`;
  }
  const label = (l) => l[lang] || (lang === 'hant' ? l.zh : '');      // the painted dish names serve both Chinese versions
  const money = (v) => v.toLocaleString('en-US', { maximumFractionDigits: 2 });

  // ---------- the letter ----------
  const sheet = $('#sheet'), cam = $('#cam'), marks = $('#marks'), ink = $('#ink');
  const L = papers.letter, [bx, by, bw, bh] = L.lines[0].box;
  marks.innerHTML =
    `<defs><filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="16"/></filter><mask id="hole"><rect width="2700" height="2500" fill="#fff"/><rect x="${bx - 14}" y="${by - 26}" width="${bw + 26}" height="${bh + 44}" rx="40" fill="#000" filter="url(#soft)"/></mask></defs>` +
    `<rect class="veil" width="2700" height="2500" mask="url(#hole)" opacity=".74"/>` +
    L.lines.map((l, i) => `<g data-i="${i}">${l.at.map((a) => `<text x="${a[0]}" y="${a[1] - 14}">${a[2]}</text>`).join('')}</g>`).join('') +
    `<g data-i="sum"><rect class="under" x="${L.sum[0]}" y="${L.sum[1]}" width="${L.sum[2]}" height="${L.sum[3]}" rx="26"/></g>`;
  let step = 0, view = null;
  // Views: the piece of the sheet that must be visible, and how far left the window may go (a museum label lies at the top left).
  const views = [
    { r: [800, 880, 300, 360] }, { r: [800, 840, 300, 400] },
    { r: [545, 860, 500, 1430], left: 452 }, { r: [300, 860, 760, 1420], left: 20, clear: true }
  ];
  function aim() {
    const v = views[step], w = sheet.clientWidth, h = sheet.clientHeight, [x, y, rw, rh] = v.r;
    const free = v.clear && innerWidth < 900 && innerHeight > innerWidth ? h - 60 : h;      // the language buttons lie on the bottom of the picture
    let s = Math.max(Math.min(w / rw, free / rh), w / 2700, h / 2500);
    let left = x + rw / 2 - w / s / 2, top = y + rh / 2 - free / s / 2;
    left = Math.max(v.left || 0, Math.min(2700 - w / s, left)); top = Math.max(0, Math.min(2500 - h / s, top));
    if (top < 480 && left < 452 && step) top = Math.min(480, 2500 - h / s);
    cam.style.transform = `scale(${s}) translate(${-left}px,${-top}px)`;
    view = { s, left, top };
    Object.assign(ink.style, { left: (bx - 20 - left) * s + 'px', top: (by - 30 - top) * s + 'px', width: (bw + 40) * s + 'px', height: (bh + 50) * s + 'px' });
  }
  function first() {
    marks.classList.toggle('far', step > 1);
    const on = (k, y) => $(`#marks [data-i="${k}"]`).classList.toggle('on', y);
    L.lines.forEach((l, i) => setTimeout(() => on(i, step > 1 || (step === 1 && i === 0)), step === 2 && i ? 500 + i * 220 : 0));
    on('sum', step === 3);
    $('.veil', marks).style.opacity = step < 2 ? .74 : 0;
    ink.hidden = step > 1;
    $('#h1').hidden = step > 0; $('#big').hidden = step === 0;
    $('#bigN').textContent = ['', '25', '5 × 25', '125'][step];
    $('#saying').innerHTML = [W.s0, W.s1, W.s2, W.s3][step];
    $('#next').textContent = [W.touch, W.n1, W.n2, W.n3][step];
    ink.setAttribute('aria-label', W.inkLabel);
    aim();
  }
  function forward() {
    if (step === 3) { $('#h2').scrollIntoView({ block: 'start' }); $('#set button').focus({ preventScroll: true }); return; }
    step++; first();
  }
  ink.addEventListener('click', () => { if (step === 0) forward(); });
  $('#next').addEventListener('click', forward);
  addEventListener('resize', () => { cam.style.transition = 'none'; aim(); requestAnimationFrame(() => { cam.style.transition = ''; }); });
  redraw.push(first);

  // ---------- a piece of a paper, enlarged ----------
  function crop(paper, box, h, maxW) {
    const p = papers[paper], [x, y, w, hh] = box, s = Math.min(h / hh, (maxW || 999) / w);
    const e = el('span', { className: 'crop' });
    Object.assign(e.style, { width: w * s + 'px', height: hh * s + 'px', backgroundImage: `url(${p.img})`, backgroundSize: `${p.w * s}px ${p.h * s}px`, backgroundPosition: `${-x * s}px ${-y * s}px` });
    e.scale = s;
    return e;
  }

  // ---------- the ten signs ----------
  const known = new Set(), groups = [['g1', [1, 2, 3]], ['g2', [6, 7, 8]], ['g3', [4, 5, 9, 0]]];
  let lastSign = {};
  redraw.push(() => {
    const set = $('#set'); set.innerHTML = '';
    groups.forEach(([k, list]) => {
      const g = el('div', { className: 'grp' }, `<p>${W[k]}</p>`), row = el('div', { className: 'row' }), real = el('div', { className: 'real' });
      const showReal = (d) => {
        real.innerHTML = ''; if (d === undefined || !window.seen[d].length) return;
        const f = el('figure'); window.seen[d].forEach(([p, b]) => f.append(crop(p, b, 84, 110)));
        f.append(el('span', {}, d === 2 ? W.realLetter : d === 5 ? W.realFirst : W.real)); real.append(f);
      };
      list.forEach((d) => {
        const b = el('button', { className: 'sign', type: 'button' }, svg(String(d)) + `<b>${d}</b>`);
        const name = () => { b.setAttribute('aria-pressed', known.has(d)); b.setAttribute('aria-label', W.signs[d] + '. ' + (known.has(d) ? d : W.show)); };
        name();
        b.addEventListener('click', () => { known.add(d); name(); lastSign[k] = d; showReal(d); });
        row.append(b);
      });
      g.append(row, real); set.append(g); showReal(lastSign[k]);
    });
  });
  known.add(2); known.add(5);

  // ---------- the line below ----------
  const below = [['元'], ['十', '元'], ['百', '元'], ['千', '元']], sizeOf = [2.5, 25, 250, 2500];
  let size = 1;
  redraw.push(() => {
    const pick = $('#pick'); pick.innerHTML = ''; pick.setAttribute('aria-label', W.pickLabel);
    below.forEach((b, i) => {
      const x = el('button', { type: 'button' }, b.join('') + (W.gloss ? `<small>${W.gloss[b[0]]}</small>` : '')); x.setAttribute('aria-pressed', i === size);
      x.addEventListener('click', () => { size = i; $$('button', pick).forEach((q, k) => q.setAttribute('aria-pressed', k === i)); show(); });
      pick.append(x);
    });
    const show = () => {
      $('#sizeLine').innerHTML = lineHTML([2, 5], below[size], size ? 0 : -1);
      $('#sizeEq').innerHTML = `${money(sizeOf[size])} <small>${W.dollars}</small>`;
    };
    show();
    $('#pair').innerHTML = [[[2, 2], ['十', '元'], '22'], [[1, 2, 3], ['百', '元'], '123'], [[3, 2, 1], ['十', '元'], '32.1']].map(([d, b, t]) => `<div><div class="ml">${lineHTML(d, b)}</div><p class="eq small">${t}</p></div>`).join('');
  });

  // ---------- writing ----------
  const pad = $('#pad'), ctx = pad.getContext('2d'), padSay = $('#padSay');
  let strokes = [], now = null, timer = 0, mine = [], fading = false;
  const inkColour = () => getComputedStyle(document.documentElement).getPropertyValue('--ink').trim();
  function paint() {
    pad.classList.toggle('old', fading);
    const d = devicePixelRatio || 1, w = pad.clientWidth, h = pad.clientHeight;
    if (pad.width !== Math.round(w * d)) { pad.width = Math.round(w * d); pad.height = Math.round(h * d); }
    ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, w, h);
    ctx.lineCap = ctx.lineJoin = 'round'; ctx.strokeStyle = ctx.fillStyle = inkColour(); ctx.lineWidth = 11;
    strokes.concat(now ? [now] : []).forEach((s) => {
      ctx.beginPath(); ctx.moveTo(s[0][0], s[0][1]);
      if (s.length < 3) { ctx.lineTo(s[s.length - 1][0] + .1, s[s.length - 1][1]); }
      else { for (let i = 1; i < s.length - 1; i++) ctx.quadraticCurveTo(s[i][0], s[i][1], (s[i][0] + s[i + 1][0]) / 2, (s[i][1] + s[i + 1][1]) / 2); ctx.lineTo(s[s.length - 1][0], s[s.length - 1][1]); }
      ctx.stroke();
    });
  }
  const at = (e) => { const r = pad.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  pad.addEventListener('pointerdown', (e) => {
    if (e.button || now) return; e.preventDefault(); pad.setPointerCapture(e.pointerId); clearTimeout(timer);
    if (fading) { strokes = []; fading = false; }
    padSay.innerHTML = ''; now = [at(e)]; paint();
  });
  pad.addEventListener('pointermove', (e) => { if (!now) return; const ev = e.getCoalescedEvents ? e.getCoalescedEvents() : []; (ev.length ? ev : [e]).forEach((q) => now.push(at(q))); paint(); });
  const lift = () => { if (!now) return; strokes.push(now); now = null; paint(); clearTimeout(timer); timer = setTimeout(judge, wait()); };
  // 1, 2, 6, 7, 4 and a lying stroke may still grow into another sign, so give the hand more time.
  function wait() { const r = window.readSign(strokes); return r.sure && [3, 5, 8, 9, 0].includes(Number(r.sign)) ? 900 : 1500; }
  pad.addEventListener('pointerup', lift); pad.addEventListener('pointercancel', lift);
  function judge() {
    const r = window.readSign(strokes);
    fading = true; paint();
    if (r.sign === null) { padSay.innerHTML = closedEight() ? W.open5 : W.none; return; }
    if (r.sign === 'ten' && r.sure) { padSay.innerHTML = W.ten; return; }
    if (r.sure) { take(r.sign); return; }
    const list = [r.sign, ...(r.maybe || [])].filter((s) => s !== 'ten' && s !== null).slice(0, 3);
    if (!list.length) { padSay.innerHTML = r.sign === 'ten' ? W.ten : W.none; return; }
    padSay.innerHTML = `<span>${list.length > 1 ? W.which : W.maybeOne()}</span>`;
    list.forEach((s) => { const b = el('button', { type: 'button' }, String(s)); b.addEventListener('click', () => take(s)); padSay.append(b); });
    const b = el('button', { type: 'button' }, W.no); b.style.fontSize = '16px'; b.addEventListener('click', wipe); padSay.append(b);
  }
  // One stroke that ends where it began and crosses itself in between: an 8 with a closed top.
  function closedEight() {
    if (strokes.length !== 1 || strokes[0].length < 12) return false;
    const s = strokes[0], xs = s.map((q) => q[0]), ys = s.map((q) => q[1]), size = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
    const end = s[s.length - 1]; if (Math.hypot(s[0][0] - end[0], s[0][1] - end[1]) > size * .3) return false;
    const side = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]), n = s.length;
    for (let i = 0; i < n - 1; i++) for (let j = i + 2; j < n - 1; j++) {
      if (j - i < n * .25 || j - i > n * .75) continue;
      if (side(s[i], s[i + 1], s[j]) * side(s[i], s[i + 1], s[j + 1]) <= 0 && side(s[j], s[j + 1], s[i]) * side(s[j], s[j + 1], s[i + 1]) <= 0) return true;
    }
    return false;
  }
  function wipe() { strokes = []; fading = false; paint(); padSay.innerHTML = W.padHint; }
  function take(s) {
    if (mine.length >= 5) { padSay.innerHTML = W.full; return; }
    if (!(s === 0 && !mine.length)) mine.push(s);
    padSay.innerHTML = W.is(s); showMine();
  }
  function showMine() {
    const box = $('#myLine'), n = mine.length;
    $('#back').disabled = $('#clear').disabled = !n;
    if (!n) { box.innerHTML = ''; $('#myEq').innerHTML = `<small>${W.myEmpty}</small>`; return; }
    const v = Number(mine.join('')), b = [['元'], ['十', '元'], ['百', '元'], ['千', '元'], ['万', '元']][n - 1];
    box.innerHTML = lineHTML(mine, b, n > 1 ? 0 : -1);
    $('#myEq').innerHTML = `${money(v)} <small>${W.dollars}</small>` + gloss(b);
  }
  const gloss = (b) => W.gloss && b.length + (b[0] !== '元') > 1 ? `<small class="gloss">${b.map((c) => `<span class="k">${c}</span> ${W.gloss[c]}`).join(', ')}</small>` : '';
  $('#back').addEventListener('click', () => { mine.pop(); wipe(); showMine(); });
  $('#clear').addEventListener('click', () => { mine = []; wipe(); showMine(); });
  const num = $('#num');
  function typed() {
    const v = Number(num.value.replace(/[,，\s]/g, '')), m = num.value.trim() && isFinite(v) ? moneyLine(v) : null;
    $('#typedLine').innerHTML = m ? lineHTML(m.digits, m.below) : '';
    $('#typedEq').innerHTML = m ? gloss(m.below) : `<small>${W.range}</small>`;
  }
  num.addEventListener('input', typed);
  redraw.push(() => { $('#back').textContent = W.back; $('#clear').textContent = W.clear; pad.setAttribute('aria-label', W.padAlt); wipe(); showMine(); typed(); });

  // ---------- the papers ----------
  $$('article').forEach((art) => {
    const key = art.dataset.paper, P = papers[key], read = new Set(); let open = -1;
    if (P.dark) art.classList.add('dark');
    redraw.push(() => {
      const T = W[key]; art.innerHTML = '';
      const pic = el('div', { className: 'pic' }); pic.style.containerType = 'inline-size';
      pic.append(el('img', { src: P.img, width: P.w, height: P.h, alt: T.alt, loading: 'lazy' }));
      const words = el('div', { className: 'words' }, `<h3>${T.h}</h3><p>${T.p}</p><p class="credit">${T.c}</p>`);
      const panel = el('div', { className: P.wide ? 'panel wide' : 'panel' }); panel.setAttribute('aria-live', 'polite');
      const pc = (v, of) => (v / of * 100) + '%';
      const buttons = P.lines.map((l, i) => {
        const b = el('button', { type: 'button' }), [x, y, w, h] = l.box;
        Object.assign(b.style, { left: pc(x, P.w), top: pc(y, P.h), width: pc(w, P.w), height: pc(h, P.h) });
        b.setAttribute('aria-label', `${W.lineLabel} ${i + 1}${label(l) ? ': ' + label(l) : ''}`);
        b.addEventListener('click', () => { read.add(i); open = i; mark(i); show(); });
        pic.append(b); return b;
      });
      const tags = {};
      function mark(i) {
        const l = P.lines[i]; buttons.forEach((b, k) => b.setAttribute('aria-pressed', k === open));
        if (tags[i]) return;
        const t = tags[i] = el('i', {}, /\?/.test(l.v) ? l.v : String(Number(l.v)) + (l.alt ? ' ?' : '') + (key === 'tax' && lang !== 'en' ? ' ' + (l.id === 'levy' ? W.mace : W.taels) : '')); t.setAttribute('aria-hidden', 'true');
        t.style.left = pc(l.box[0] + l.box[2] / 2 + (l.tag || 0), P.w); t.style.top = pc(l.box[1] + (l.under ? l.box[3] : 0), P.h); t.classList.toggle('under', !!l.under); pic.append(t);
      }
      function show() {
        panel.innerHTML = ''; panel.toggleAttribute('data-empty', open < 0);
        if (open < 0) { panel.textContent = W.touchLine; return; }
        const l = P.lines[open], wide = innerWidth >= 900;
        if (l.at) {
          const strip = el('div', { className: 'strip' }), z = l.zoom || l.box, c = crop(key, z, P.wide ? 190 : wide ? 190 : 82, P.wide ? Math.min(360, innerWidth - 44) : wide ? 360 : 170);
          l.at.forEach((a) => { const n = el('i', {}, a[1]); n.style.left = (a[0] - z[0]) * c.scale + 'px'; strip.append(n); });
          strip.append(c); panel.append(strip);
        }
        const say = { menu: [label(l), W.hk], bill: [label(l), W.hk], tax: [T[l.id], l.id === 'levy' ? W.mace : W.taels], rent: [T.t, ''] }[key];
        const v = key === 'rent' ? '3 8' : l.v + (l.alt ? ` <small>${W.or}</small> ${l.alt}` : '');
        panel.append(el('div', {}, `<p class="who">${say[0]}</p><p class="eq">${v} <small>${say[1]}</small></p>`));
        let more = l.note ? T[l.note] : T[l.id + 'More'] || (key === 'rent' ? T.more : '');
        if (key === 'bill' && !l.total && read.size > 1) {
          const add = (f) => [...read].reduce((s, i) => s + (P.lines[i].total ? 0 : f(P.lines[i])), 0).toFixed(2);   // a doubtful line counts with both its readings
          const low = add((q) => Math.min(q.v, q.alt || q.v)), high = add((q) => Math.max(q.v, q.alt || q.v));
          more = (more ? more + ' ' : '') + W.soFar([...read].filter((i) => !P.lines[i].total).length, low === high ? low : low + W.to + high);
        }
        if (more) panel.append(el('p', { className: 'more' }, more));
      }
      art.append(pic, words, panel);
      const keep = open; read.forEach((i) => { open = i; mark(i); }); open = keep; if (open >= 0) mark(open);
      buttons.forEach((b, k) => b.setAttribute('aria-pressed', k === open)); show();
    });
  });

  // ---------- language ----------
  function speak() {
    W = window.words[lang];
    document.documentElement.lang = { en: 'en', zh: 'zh-Hans', hant: 'zh-Hant' }[lang]; if (!document.documentElement.dataset.start) document.title = W.title;
    $$('#lang [data-lang]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.lang === lang));
    $$('[data-t]').forEach((e) => { e.innerHTML = W[e.dataset.t]; });
    $$('[data-alt]').forEach((e) => { e.alt = W[e.dataset.alt]; });
    $$('[data-h]').forEach((e) => { e.innerHTML = W[e.dataset.h] || (window.notes && window.notes[lang]) || ''; });
    redraw.forEach((f) => f());
  }
  function turn(l, once) { lang = l; if (!once) try { localStorage.setItem('money-line', lang); } catch (e) { /* private window */ } speak(); }      // once: not remembered
  $$('#lang [data-lang]').forEach((b) => b.addEventListener('click', () => turn(b.dataset.lang)));
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change', () => paint());
  speak();
  window.page = { crop, lang: () => lang, speak: turn, said: (f) => redraw.push(f), go: (n) => { step = n; first(); }, judge: (s) => window.readSign(s) };
})();
