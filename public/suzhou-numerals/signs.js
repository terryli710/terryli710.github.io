// The ten signs as brush strokes, and the two rules that turn a number into a money line.
(function (root) {
  'use strict';
  // Each stroke: centre line in a 100 x 100 box, then width at start, middle and end.
  const S = {
    '1': [[[[49, 12], [51, 48], [48, 88]], 11, 9, 7]],
    '2': [[[[31, 20], [36, 48], [35, 82]], 11, 10, 7], [[[66, 12], [67, 48], [64, 88]], 11, 9, 6]],
    '3': [[[[20, 24], [25, 50], [24, 78]], 11, 9, 7], [[[49, 18], [51, 48], [50, 82]], 10, 9, 7], [[[78, 12], [78, 48], [75, 88]], 11, 9, 6]],
    '1h': [[[[12, 54], [46, 50], [88, 48]], 9, 8, 11]],
    '2h': [[[[24, 36], [50, 33], [76, 31]], 9, 8, 11], [[[12, 72], [48, 69], [88, 67]], 9, 8, 12]],
    '3h': [[[[24, 24], [50, 21], [76, 19]], 9, 8, 11], [[[28, 51], [50, 49], [72, 47]], 9, 7, 10], [[[12, 80], [48, 77], [88, 75]], 9, 8, 12]],
    '4': [[[[76, 12], [54, 46], [16, 84]], 11, 9, 4], [[[24, 18], [48, 46], [84, 84]], 7, 9, 13]],
    '5': [[[[33, 12], [36, 34], [60, 52], [68, 72], [50, 88], [32, 74], [42, 54], [64, 36], [84, 12]], 11, 8, 4]],
    '6': [[[[44, 14], [48, 30], [48, 52]], 15, 12, 8], [[[12, 58], [48, 54], [88, 51]], 9, 8, 12]],
    '7': [[[[44, 8], [48, 24], [48, 42]], 15, 12, 8], [[[18, 47], [50, 43], [82, 40]], 9, 8, 11], [[[12, 78], [48, 74], [88, 71]], 9, 8, 12]],
    '8': [[[[44, 5], [48, 18], [48, 33]], 15, 12, 8], [[[18, 38], [50, 34], [82, 31]], 9, 8, 11], [[[26, 60], [50, 57], [74, 55]], 8, 7, 10], [[[12, 86], [48, 82], [88, 79]], 9, 8, 12]],
    '9': [[[[44, 8], [38, 22], [22, 38]], 10, 8, 4], [[[36, 28], [56, 25], [78, 22]], 7, 7, 9], [[[70, 24], [54, 58], [16, 90]], 9, 8, 3], [[[34, 42], [54, 64], [88, 88]], 6, 9, 13]],
    '0': [[[[52, 18], [26, 32], [22, 58], [44, 82], [72, 70], [80, 42], [62, 20], [50, 19]], 8, 8, 7]],
    // the words of the line below, for the price the visitor writes in the tour
    '十': [[[[12, 47], [48, 44], [88, 42]], 9, 8, 12], [[[51, 10], [51, 50], [49, 92]], 11, 9, 6]],
    '元': [[[[28, 21], [50, 19], [72, 17]], 9, 8, 11], [[[10, 45], [48, 42], [90, 40]], 9, 8, 12], [[[40, 45], [36, 66], [13, 91]], 10, 8, 3], [[[60, 43], [58, 70], [66, 86], [84, 85], [90, 68]], 10, 9, 4]],
    '百': [[[[12, 17], [50, 14], [88, 12]], 9, 8, 12], [[[50, 16], [44, 28], [34, 38]], 9, 7, 3], [[[28, 40], [29, 66], [30, 94]], 10, 8, 7], [[[28, 42], [50, 40], [73, 38]], 8, 7, 10], [[[73, 38], [73, 66], [71, 95]], 10, 9, 7], [[[31, 64], [50, 63], [70, 62]], 7, 6, 7], [[[31, 88], [50, 87], [70, 86]], 7, 6, 7]],
    '千': [[[[70, 9], [52, 17], [26, 23]], 11, 8, 3], [[[11, 48], [48, 45], [89, 43]], 9, 8, 12], [[[50, 20], [51, 56], [49, 94]], 10, 9, 6]],
    '万': [[[[11, 21], [50, 18], [89, 16]], 9, 8, 12], [[[43, 48], [60, 46], [77, 45]], 8, 7, 10], [[[77, 45], [75, 70], [67, 90], [54, 84]], 10, 9, 3], [[[47, 20], [42, 56], [13, 91]], 10, 8, 3]],
    '毛': [[[[68, 9], [48, 16], [24, 21]], 10, 8, 3], [[[18, 40], [50, 37], [80, 34]], 8, 7, 10], [[[10, 61], [50, 57], [88, 52]], 8, 7, 11], [[[47, 18], [46, 60], [54, 86], [80, 87], [90, 70]], 10, 9, 4]]
  };
  function spline(p, n) {
    const out = [], g = (i) => p[Math.max(0, Math.min(p.length - 1, i))];
    for (let i = 0; i < p.length - 1; i++) for (let k = 0; k < n; k++) {
      const t = k / n, a = g(i - 1), b = g(i), c = g(i + 1), d = g(i + 2);
      out.push([0, 1].map((j) => 0.5 * (2 * b[j] + (c[j] - a[j]) * t + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t * t + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t * t * t)));
    }
    out.push(p[p.length - 1]);
    return out;
  }
  function brush([line, w0, w1, w2]) {
    const p = spline(line, 14), L = [], R = [], n = p.length - 1;
    p.forEach((q, i) => {
      const a = p[Math.max(0, i - 1)], b = p[Math.min(n, i + 1)], len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const t = i / n, w = (t < 0.5 ? w0 + (w1 - w0) * t * 2 : w1 + (w2 - w1) * (t - 0.5) * 2) / 2;
      const nx = -(b[1] - a[1]) / len * w, ny = (b[0] - a[0]) / len * w;
      L.push([q[0] + nx, q[1] + ny]); R.push([q[0] - nx, q[1] - ny]);
    });
    const f = (q) => q[0].toFixed(1) + ' ' + q[1].toFixed(1);
    const cap = (w) => `A${(w / 2).toFixed(1)} ${(w / 2).toFixed(1)} 0 0 0 `;
    return 'M' + L.map(f).join('L') + cap(w2) + f(R[n]) + 'L' + R.reverse().map(f).join('L') + cap(w0) + f(L[0]) + 'Z';
  }
  const svg = (key) => `<svg class="sg" viewBox="0 0 100 100" aria-hidden="true">${S[key].map((s) => `<path d="${brush(s)}"/>`).join('')}</svg>`;

  // 1, 2 and 3 side by side: the first stands, the next lies, and so on. Any other digit starts again.
  function forms(digits) {
    let run = 0;
    return digits.map((d) => {
      if (d >= 1 && d <= 3) { run++; return run % 2 ? String(d) : d + 'h'; }
      run = 0; return String(d);
    });
  }
  // A number (0.1 to 99999.99) as { digits, below }. The word below gives the size of the first digit.
  function moneyLine(value) {
    const cents = Math.round(value * 100);
    if (!(cents >= 10 && cents <= 9999999)) return null;
    const s = String(cents), place = s.length - 3;            // 0 = ones, 1 = tens, -1 = tenths
    const digits = s.replace(/0+$/, '').split('').map(Number);
    if (place === 1 && digits.length === 1) digits.push(0);     // 10, 20 .. 90 keep one ring, as 90 does on the menu
    return { digits, below: place < 0 ? ['毛'] : [['元'], ['十', '元'], ['百', '元'], ['千', '元'], ['万', '元']][place] };
  }
  const api = { S, svg, forms, moneyLine };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.signs = api;
})(typeof window !== 'undefined' ? window : globalThis);
