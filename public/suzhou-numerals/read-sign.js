// Reads one finger-drawn Suzhou numeral. Plain geometry: no network, no model, no library.
//   readSign([[[x, y], ...], ...])  ->  { sign, sure, maybe, why }
// sign: 1..9, 0, "ten", or null for "I cannot read this". sure: false means "it could also be `maybe`".
// The rules look only at shape and position, never at the order or direction of the strokes.
(function (root) {
  'use strict';

  // ---------- small geometry helpers (y grows downwards, angles are in degrees) ----------
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const pathLength = (p) => { let s = 0; for (let i = 1; i < p.length; i++) s += dist(p[i - 1], p[i]); return s; };
  // Angle of a line without direction: 0 = flat, 90 = upright, positive = rising to the right.
  const fold = (d) => { while (d <= -90) d += 180; while (d > 90) d -= 180; return d; };
  const lineAngle = (a, b) => fold(Math.atan2(a[1] - b[1], b[0] - a[0]) * 180 / Math.PI);
  const angleGap = (p, q) => Math.abs(fold(p - q));
  const box = (p) => {
    const x = p.map((q) => q[0]), y = p.map((q) => q[1]);
    const x0 = Math.min(...x), y0 = Math.min(...y), w = Math.max(...x) - x0, h = Math.max(...y) - y0;
    return { x0, y0, w, h, size: Math.max(w, h) };
  };
  // How far the pen turns at b on the way a -> b -> c: 0 = straight on, 180 = back; the sign is the side.
  const turnAt = (a, b, c) => {
    const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - b[0], vy = c[1] - b[1];
    return Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy) * 180 / Math.PI;
  };
  // How far p lies off the line a-b, with its side as the sign.
  const offLine = (p, a, b) => ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / (dist(a, b) || 1);
  // Points at even steps along the line; both ends stay.
  function evenly(p, step) {
    const out = [p[0]];
    let next = step;
    for (let i = 1; i < p.length; i++) {
      const a = p[i - 1], b = p[i], d = dist(a, b);
      for (; next < d; next += step) out.push([a[0] + (b[0] - a[0]) * next / d, a[1] + (b[1] - a[1]) * next / d]);
      next -= d;
    }
    return p.length > 1 ? out.concat([p[p.length - 1]]) : out;
  }
  // Keep only the points that matter for the shape (Douglas-Peucker).
  function simplify(p, tol) {
    const end = p.length - 1, closed = dist(p[0], p[end]) < 2 * tol;
    let far = tol, at = 0;
    for (let i = 1; i < end; i++) {
      const d = closed ? Math.min(dist(p[i], p[0]), dist(p[i], p[end])) : Math.abs(offLine(p[i], p[0], p[end]));
      if (d > far) { far = d; at = i; }
    }
    return at ? simplify(p.slice(0, at + 1), tol).slice(0, -1).concat(simplify(p.slice(at), tol)) : [p[0], p[end]];
  }
  // Where the lines a-b and c-d meet: t along a-b and u along c-d (0..1 is inside the piece).
  function meet(a, b, c, d) {
    const rx = b[0] - a[0], ry = b[1] - a[1], sx = d[0] - c[0], sy = d[1] - c[1], den = rx * sy - ry * sx;
    if (Math.abs(den) < 1e-9) return null;
    const t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / den, u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / den;
    return { t, u, at: [a[0] + rx * t, a[1] + ry * t] };
  }
  const inside = (m) => m && m.t >= 0 && m.t <= 1 && m.u >= 0 && m.u <= 1;

  // ---------- answers ----------
  // A rule collects doubts. One doubt is enough to make the answer unsure; a broken rule gives no answer.
  const NO = (why) => ({ sign: null, sure: false, maybe: [], why });
  function answer(sign, why, doubts) {
    return { sign, sure: doubts.length === 0, maybe: [...new Set(doubts.flat())].filter((s) => s !== sign), why };
  }
  // Compare a measure with two limits: below `good` fine, below `bad` doubtful, above that broken.
  function grade(value, good, bad, doubts, also) {
    if (value > bad) return false;
    if (value > good) doubts.push(also || []);
    return true;
  }

  // ---------- from strokes to clean lines ----------
  function clean(strokes) {
    const number = (p) => p && Number.isFinite(p[0]) && Number.isFinite(p[1]);
    const list = (strokes || []).map((s) => (s || []).filter(number)).filter((s) => s.length);
    const size = list.length ? box(list.flat()).size : 0, speck = (s) => box(s).size < 0.035 * size;
    if (list.reduce((t, s) => t + pathLength(s), 0) > 20 * size) return { size, lines: [], specks: [] }; // a scribble
    return { size, lines: list.filter((s) => !speck(s)).map((s) => smooth(s, size / 48)), specks: list.filter(speck).map((s) => s[0]) };
  }
  // A light average over five neighbours takes out the shake of the hand.
  function smooth(p, step) {
    const out = evenly(p, step);
    return out.map((q, i) => {
      const k = Math.min(2, i, out.length - 1 - i), near = out.slice(i - k, i + k + 1);
      return [0, 1].map((c) => near.reduce((t, r) => t + r[c], 0) / near.length);
    });
  }
  // Two strokes whose ends touch were meant as one line (a ring from two arcs, a hook and then a loop).
  function joinEnds(lines, reach) {
    const closed = (p) => dist(p[0], p[p.length - 1]) < reach;
    let best = null;
    lines.forEach((p, i) => lines.slice(0, i).forEach((q, j) => {
      if (closed(p) || closed(q)) return;
      for (const a of [p, p.slice().reverse()]) for (const b of [q, q.slice().reverse()]) {
        const d = dist(a[a.length - 1], b[0]);
        if (d < reach && (!best || d < best.d)) best = { d, i, j, line: a.concat(b) };
      }
    }));
    return best ? joinEnds(lines.filter((p, k) => k !== best.i && k !== best.j).concat([best.line]), reach) : lines;
  }

  // ---------- 0: a closed ring ----------
  function readRing(line, size, sparse) {
    // The ends may overlap or miss each other a little: find the best place to close the line.
    const n = line.length, step = pathLength(line) / n;
    let best = null;
    for (let i = 0; i < n * 0.2; i++) for (let j = n - 1; j > n * 0.8 && j > i + 2; j--) {
      const gap = dist(line[i], line[j]), tail = Math.max(i, n - 1 - j) * step, cost = gap + 0.3 * (i + n - 1 - j) * step;
      if (!best || cost < best.cost) best = { cost, gap, tail, i, j };
    }
    if (!best) return null;
    const ring = line.slice(best.i, best.j + 1), b = box(ring);
    const { round, corner } = roundness(ring), doubts = []; // round: circle 1, square 0.79, triangle 0.6
    if (Math.min(b.w, b.h) < 0.15 * size || !grade(best.gap / b.size, 0.22, 0.42, doubts) || !grade(best.tail / b.size, 0.3, 0.45, doubts) ||
      !grade(1 - round, 0.2, 0.26, doubts) || !grade(corner, sparse ? 90 : 72, 100, doubts)) return null;
    return answer(0, 'ring', doubts);
  }
  // Even out a long or leaning oval first, then compare with a circle.
  function roundness(p) {
    const even = evenly(p.concat([p[0]]), (pathLength(p) + dist(p[0], p[p.length - 1])) / 48).slice(0, -1), n = even.length;
    const mean = (f) => even.reduce((t, q) => t + f(q), 0) / n;
    const mx = mean((q) => q[0]), my = mean((q) => q[1]);
    const xx = mean((q) => (q[0] - mx) ** 2), yy = mean((q) => (q[1] - my) ** 2), xy = mean((q) => (q[0] - mx) * (q[1] - my));
    const l = Math.sqrt(xx) || 1, m = xy / l, k = Math.sqrt(Math.max(yy - m * m, 1e-9));
    const w = even.map((q) => { const x = (q[0] - mx) / l; return [x, (q[1] - my - m * x) / k]; });
    // The sharpest bend, seen over a twelfth of the way on both sides: circle 30, five corners 72, square 90.
    const at = (i) => w[(i + n) % n], part = Math.round(n / 12);
    let area = 0, corner = 0, around = 0;
    for (let i = 0; i < n; i++) {
      const a = at(i), b = at(i + 1);
      area += (a[0] * b[1] - b[0] * a[1]) / 2;
      around += dist(a, b);
      corner = Math.max(corner, Math.abs(turnAt(at(i - part), a, at(i + part))));
    }
    return { round: 4 * Math.PI * Math.abs(area) / (around * around), corner };
  }

  // ---------- 5, and a 4 drawn in one go: a line that crosses itself once ----------
  function readLoop(line) {
    const b = box(line);
    if (Math.min(b.w, b.h) < 0.12 * b.size) return null;
    const p = simplify(line, 0.012 * b.size).map((q) => [(q[0] - b.x0) / b.w, (q[1] - b.y0) / b.h]); // unit box
    const hits = [], doubts = [];
    for (let i = 0; i + 1 < p.length; i++) for (let j = i + 2; j + 1 < p.length; j++) {
      const m = meet(p[i], p[i + 1], p[j], p[j + 1]), loop = inside(m) && [m.at, ...p.slice(i + 1, j + 1), m.at];
      if (loop && box(loop).size > 0.12) hits.push({ at: m.at, loop, one: [...p.slice(0, i + 1), m.at], two: [m.at, ...p.slice(j + 1)] });
    }
    if (hits.length !== 1) return null;
    const { at, loop, one, two } = hits[0], lb = box(loop);
    const tips = [one[0], two[two.length - 1]].map((q) => [q[0] - at[0], q[1] - at[1]]);
    const cx = lb.x0 + lb.w / 2 - at[0], cy = lb.y0 + lb.h / 2 - at[1];
    const down = Math.atan2(Math.abs(cx), cy) * 180 / Math.PI; // 0 = the loop hangs straight below, 90 = beside
    const short = Math.min(pathLength(one), pathLength(two)), open = Math.abs(tips[0][0] - tips[1][0]) / (box([...one, ...two]).w || 1);
    if (down < 60) {
      const low = Math.max(tips[0][1], tips[1][1]); // both tails must end above the crossing, and apart
      if (!grade(low, -0.14, -0.06, doubts) || !grade(-short, -0.2, -0.12, doubts) || !grade(-open, -0.5, -0.35, doubts) ||
        !grade(down, 45, 60, doubts, [4]) || !grade(-lb.size, -0.25, -0.15, doubts, [4])) return null;
      return answer(5, 'loop-below', doubts);
    }
    // A loop beside the crossing: a 4 whose two strokes were not lifted apart.
    const away = tips.every((q) => q[0] * cx < 0 && Math.abs(q[0]) > 0.2), spread = Math.abs(tips[0][1] - tips[1][1]);
    if (down > 120 || !away || spread < 0.4) return null;
    if (down < 65 || down > 115 || spread < 0.6) doubts.push([5]);
    return answer(4, 'cross-one-stroke', doubts);
  }

  // ---------- straight pieces ----------
  // Cut a line at its sharp corners. Every piece knows its two ends, angle, length and how much it bows.
  function pieces(line, size, id) {
    const p = simplify(line, 0.05 * size);
    for (let i = 1; i + 2 < p.length; i++) { // a rounded corner has two half turns: make it one corner
      const s = turnAt(p[i - 1], p[i], p[i + 1]), t = turnAt(p[i], p[i + 1], p[i + 2]);
      if (s * t <= 0 || dist(p[i], p[i + 1]) > 0.24 * size || Math.abs(s + t) < 60 || Math.abs(s + t) > 170) continue;
      const m = meet(p[i - 1], p[i], p[i + 1], p[i + 2]);
      if (m && dist(m.at, p[i]) < 0.3 * size && dist(m.at, p[i + 1]) < 0.3 * size) p.splice(i, 2, m.at);
    }
    const out = [];
    let from = 0;
    for (let i = 1; i < p.length; i++) {
      const turn = i + 1 < p.length ? turnAt(p[i - 1], p[i], p[i + 1]) : 180;
      if (Math.abs(turn) < 55) continue;
      const run = p.slice(from, i + 1), a = run[0], b = run[run.length - 1], len = dist(a, b) || 1e-6;
      const off = run.map((q) => offLine(q, a, b)); // on both sides, so a wave counts too
      const bow = len < 0.5 * pathLength(run) ? 9 : (Math.max(...off) - Math.min(...off)) / len; // 9: it comes back to its start
      out.push({ a, b, pts: run, len, angle: lineAngle(a, b), id, turn, bow });
      from = i;
    }
    return out;
  }
  // Bars drawn without lifting the finger look like a Z: remove the slanted way back between two flat bars.
  function dropWayBack(row) {
    return row.filter((s, i) => {
      const p = row[i - 1], n = row[i + 1];
      const back = p && n && Math.abs(s.angle) > Math.max(Math.abs(p.angle), Math.abs(n.angle)) && Math.abs(p.angle) < 40 &&
        angleGap(p.angle, n.angle) < 30 && Math.abs(p.turn) > 100 && Math.abs(s.turn) > 100 && p.turn * s.turn < 0;
      if (back) p.joined = n.joined = true;
      return !back;
    });
  }
  const longest = (set) => set.reduce((l, s) => (s.len > l.len ? s : l));
  // A short flick at the start or the end of a stroke comes from the brush, not from the sign.
  function dropFlicks(row, most) {
    const r = row.map((s) => ({ ...s, lost: 0 })), main = longest(r); // lost: how much was cut off, compared with what stays
    const flick = (s) => s !== main && pathLength(s.pts) < Math.min(most, 0.35 * main.len);
    while (flick(r[0])) main.lost += pathLength(r.shift().pts) / main.len;
    while (flick(r[r.length - 1])) main.lost += pathLength(r.pop().pts) / main.len;
    return r;
  }

  // ---------- 1, 2, 3 and 6, 7, 8: lines that do not cross ----------
  const mid = (s) => [(s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2];
  // Parallel lines lying side by side (or above each other), not end to end.
  function stacked(set, size, doubts) {
    const base = longest(set).angle; // the mean direction, seen from the longest line
    const mean = base + set.reduce((t, s) => t + fold(s.angle - base) * s.len, 0) / set.reduce((t, s) => t + s.len, 0);
    const c = Math.cos(mean * Math.PI / 180), d = -Math.sin(mean * Math.PI / 180);
    const row = set.map((s) => {
      const m = mid(s), ends = [s.a, s.b].map((q) => q[0] * c + q[1] * d);
      return { at: m[1] * c - m[0] * d, lo: Math.min(...ends), hi: Math.max(...ends), s };
    }).sort((p, q) => p.at - q.at);
    for (let i = 1; i < row.length; i++) {
      const p = row[i - 1], q = row[i], shared = Math.min(p.hi, q.hi) - Math.max(p.lo, q.lo);
      if (!grade((p.at - q.at) / size, -0.07, -0.035, doubts) || !grade(angleGap(p.s.angle, q.s.angle), 20, 32, doubts) ||
        !grade(-shared / Math.min(p.s.len, q.s.len), -0.35, -0.05, doubts)) return false;
    }
    return true;
  }
  function readParallel(set, size) {
    const doubts = [];
    if (set.length > 3 || !set.every((s) => grade(s.bow + s.lost, 0.2, 0.36, doubts)) || !stacked(set, size, doubts)) return null;
    if (Math.abs(Math.abs(longest(set).angle) - 46) < 6) doubts.push([]); // neither flat nor upright
    if (new Set(set.map((s) => s.id)).size < set.length) doubts.push([]); // lines joined to each other: a V, a Z
    return answer(set.length, 'lines-' + set.length, doubts);
  }
  function readTickOverBars(set, size) {
    let best = null;
    for (const tick of set) {
      const bars = set.filter((s) => s !== tick), doubts = [], one = bars.length === 1;
      const same = bars.length < 3 ? [bars.length + 1] : []; // what it is if the tick is one more bar
      if (!bars.length || bars.length > 3) continue;
      if (!stacked(bars, size, doubts) || !bars.every((s) => grade(s.bow, 0.17, 0.26, doubts))) continue;
      const lead = bars.reduce((l, s) => (mid(s)[1] < mid(l)[1] ? s : l)); // the top bar
      const tilt = bars.reduce((t, s) => t + s.angle, 0) / bars.length;
      if (!grade(Math.abs(tilt), 33, 45, doubts) || !grade(tick.bow, 0.22, 0.32, doubts)) continue;
      const dot = tick.len < 0.35 * longest(bars).len; // a dot may lie flatter than an upright
      if (!grade(-angleGap(tick.angle, tilt), dot ? -28 : -42, dot ? -16 : -26, doubts, same)) continue;
      if (!dot && !grade(-Math.abs(tick.angle), -40, -30, doubts)) continue;
      const [l, r] = lead.a[0] < lead.b[0] ? [lead.a, lead.b] : [lead.b, lead.a];
      const w = r[0] - l[0], barY = (q) => l[1] + (r[1] - l[1]) * (q[0] - l[0]) / w;
      // Height over the top bar, measured straight up. The foot may poke a little through the bar.
      const [foot, head] = tick.a[1] - barY(tick.a) > tick.b[1] - barY(tick.b) ? [tick.a, tick.b] : [tick.b, tick.a];
      const up = barY(head) - head[1], poke = foot[1] - barY(foot);
      const deep = poke / (up + Math.max(poke, 0)), outside = Math.max(l[0] - foot[0], foot[0] - r[0]) / w;
      if (up <= 0 || !grade(deep, one ? 0.15 : 0.22, one ? 0.22 : 0.35, doubts, one ? ['ten'] : [])) continue;
      if (bars.some((s) => s !== lead && foot[1] > mid(s)[1] - 0.03 * size)) continue; // it reaches the next bar: 士
      if (!grade(tick.lost, 0.2, 0.7, doubts) || !grade(-poke / size, 0.45, 0.65, doubts) || !grade(outside, 0.08, 0.3, doubts)) continue;
      if (tick.id === lead.id && !lead.joined && !tick.joined) { // one joined L: the corner is at the left end
        if (foot[0] > l[0] + w / 2) doubts.push([]);
        const back = Math.atan2(l[0] - head[0], up) * 180 / Math.PI;
        // Leaning away from the bar: a V or a check mark. A bent back: an Arabic 2. Both sides slanted: a "<".
        if (!grade(back, 16, 28, doubts) || !grade(tick.bow, 0.1, 0.16, doubts) ||
          !grade(Math.abs(lead.angle), 24, 34, doubts)) continue;
      }
      const a = answer(5 + bars.length, 'tick-over-' + bars.length, doubts);
      if (!best || (a.sure && !best.sure)) best = a;
    }
    return best;
  }

  // ---------- 4, ten and 9: lines that cross ----------
  function crossings(set, size) {
    const found = [];
    set.forEach((one, i) => set.slice(i + 1).forEach((two) => {
      let at = null;
      for (let k = 1; k < one.pts.length; k++) for (let m = 1; m < two.pts.length; m++) {
        const x = meet(one.pts[k - 1], one.pts[k], two.pts[m - 1], two.pts[m]);
        if (inside(x)) at = x.at;
      }
      const arms = at && [one, two].map((s) => [dist(at, s.a), dist(at, s.b)]);
      const real = at && arms.every((r) => Math.min(...r) > 0.05 * size && Math.min(...r) > 0.1 * (r[0] + r[1]));
      if (real) found.push({ at, one, two, arms }); // lines that only touch do not count
    }));
    return found;
  }
  // Direction of a piece close to the crossing: curved ends do not matter there.
  function angleNear(s, at, reach) {
    const near = evenly(s.pts, reach / 10).filter((q) => dist(q, at) <= reach);
    return lineAngle(near[0], near[near.length - 1]);
  }
  function readCross(x, set, size) {
    const doubts = [], p = angleNear(x.one, x.at, 0.25 * size), q = angleNear(x.two, x.at, 0.25 * size);
    // Drawn in one go, the way round from one stroke of the X to the other is not a part of the sign.
    const i = set.indexOf(x.one), j = set.indexOf(x.two);
    const between = (s, k) => x.one.id === x.two.id && k > i && k < j;
    const wayRound = (s, k) => between(s, k) && mid(s)[1] > x.at[1] - 0.08 * size;
    if (set.filter(between).length > 1 && !set.some(wayRound)) return null; // a loop over the crossing
    if (set.some(wayRound)) doubts.push([]);
    const rest = set.filter((s, k) => k !== i && k !== j && !wayRound(s, k));
    // Turn of the whole cross: 0 = a slanted X, 45 = an upright cross.
    const half = Math.abs((p + q) / 2) % 90, lean = Math.min(half, 90 - half);
    const flat = Math.min(Math.abs(p), Math.abs(q)), steep = Math.max(Math.abs(p), Math.abs(q));
    const share = Math.min(...x.arms.map((r) => Math.min(...r) / (r[0] + r[1])));
    if (!grade(-angleGap(p, q), -32, -20, doubts) || !grade(Math.max(x.one.bow, x.two.bow), 0.22, 0.32, doubts) ||
      !grade(Math.max(x.one.lost, x.two.lost), rest.length ? 0.36 : 0.26, 0.5, doubts, rest.length ? [] : [9])) return null;
    if (!rest.length && lean > 26) {
      if (!grade(flat, 24, 38, doubts, [4]) || !grade(-steep, -64, -50, doubts, [4])) return null;
      if (lean < 31) doubts.push([4]);
      const s = Math.abs(p) > Math.abs(q) ? x.one : x.two, low = s.a[1] > s.b[1] ? s.a : s.b; // the upright and its foot
      const under = dist(low, x.at) / (dist(s.a, x.at) + dist(s.b, x.at));
      if (under < 0.2) return answer(6, 'tick-through-bar', under < 0.15 ? doubts : [['ten']]);
      if (under < 0.27 || share < 0.16) doubts.push(under < 0.27 ? [6] : []);
      return answer('ten', 'cross-upright', doubts);
    }
    if (lean > 26) return null;
    if (lean > 20 || share < 0.15) doubts.push(rest.length || lean <= 20 ? [] : ['ten']);
    return rest.length ? readNine(x, rest, size, doubts) : answer(4, 'cross-slanted', doubts);
  }
  // 9: over the X a flat bar, and over the bar a tick, a dot or a slanted stroke.
  function readNine(x, rest, size, doubts) {
    const wide = box([x.one.a, x.one.b, x.two.a, x.two.b]);
    if (rest.length > 2 || rest.some((s) => mid(s)[1] > x.at[1] - 0.08 * size)) return null;
    if (rest.length === 1) return answer(9, 'cross-and-one', [[4]]);
    const [tick, bar] = Math.abs(rest[0].angle) > Math.abs(rest[1].angle) ? rest : [rest[1], rest[0]];
    const over = Math.min(tick.a[1], tick.b[1]) - mid(bar)[1], m = mid(tick)[0]; // the tick starts over the bar
    if (!grade(Math.abs(bar.angle), 32, 45, doubts) || !grade(-angleGap(tick.angle, bar.angle), -30, -18, doubts) ||
      !grade(bar.bow, 0.17, 0.3, doubts) || !grade(tick.bow, 0.2, 0.3, doubts) || !grade(over / size, -0.05, 0.02, doubts) ||
      m < wide.x0 - 0.2 * size || m > wide.x0 + wide.w + 0.1 * size) return null;
    return answer(9, 'cross-under-bar', doubts);
  }

  // ---------- all rules together ----------
  function readPieces(set, size) {
    if (!set.length || set.length > 5) return null;
    const hits = crossings(set, size);
    if (!hits.length) {
      const a = readParallel(set, size), b = readTickOverBars(set, size);
      if (!a || !b) return a || b;
      return a.sure && !b.sure ? answer(a.sign, a.why, [[b.sign]]) : answer(b.sign, b.why, [[a.sign]]);
    }
    if (hits.length > 1 && (hits.length > 2 || set.length !== 4)) return null;
    hits.sort((p, q) => q.at[1] - p.at[1]); // the X of a 9 is the lowest crossing
    const poked = hits.length === 1 && set.length > 2 && readTickOverBars(set, size); // the foot went through the top bar
    return poked || readCross(hits[0], set, size);
  }
  function readSign(strokes) {
    const { lines, size, specks } = clean(strokes);
    if (!lines.length || size < 16) return NO(size < 16 ? 'too-small' : 'dots-or-scribble');
    const chains = lines.length > 9 ? lines : joinEnds(lines, 0.06 * size);
    if (chains.length > 5) return NO('too-many');
    let r = null;
    if (chains.length === 1) {
      const ring = readRing(chains[0], size, strokes.flat().length < 10); // too few points to judge corners
      r = ring && ring.sure ? ring : readLoop(chains[0]) || ring;
    }
    if (!r) {
      const rows = chains.map((c, i) => dropWayBack(pieces(c, size, i)));
      const tidy = readPieces(rows.map((s) => dropFlicks(s, 0.25 * size)).flat(), size);
      const full = readPieces(rows.map((s) => dropFlicks(s, 0.13 * size)).flat(), size); // a short bar may be meant
      r = !tidy || (full && full.sure) ? full : tidy;
      if (tidy && full && full.sure && tidy.sign !== full.sign) r = tidy.sure ? answer(tidy.sign, tidy.why, [[full.sign]])
        : answer(full.sign, full.why, [[tidy.sign]]);
    }
    // A light tap over flat bars may be the dot of 6, 7 or 8, or just dirt.
    const b = box(lines.flat()), tap = specks.some((q) => q[1] < b.y0 && q[0] > b.x0 && q[0] < b.x0 + b.w);
    if (tap && r && r.sign >= 1 && r.sign <= 3 && b.w > b.h) r = answer(r.sign + 5, 'tap-over-bars', [[r.sign]]);
    return r || NO('no-rule');
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = readSign;
  else root.readSign = readSign;
})(typeof window !== 'undefined' ? window : this);
