/* Sun, moon and stars over one place. Formulas: J. Meeus, Astronomical Algorithms, 2nd ed.,
   chapters 7, 12, 13, 16, 22, 25, 40, 47, 48. Checked in test/ against JPL Horizons and the US Naval Observatory. */
(function (root) {
  const R = Math.PI / 180, sin = d => Math.sin(d * R), cos = d => Math.cos(d * R);
  const mod = (a, n) => ((a % n) + n) % n;
  const DT = 69.2; // terrestrial minus universal time, seconds, 2026-27
  const jd = ms => ms / 86400000 + 2440587.5;
  function frame(ms) {
    const J = jd(ms), T = (J + DT / 86400 - 2451545) / 36525, om = 125.04452 - 1934.136261 * T;
    const L = 280.4665 + 36000.7698 * T, Lm = 218.3165 + 481267.8813 * T;
    const dpsi = (-17.2 * sin(om) - 1.32 * sin(2 * L) - 0.23 * sin(2 * Lm) + 0.21 * sin(2 * om)) / 3600;
    const deps = (9.2 * cos(om) + 0.57 * cos(2 * L) + 0.1 * cos(2 * Lm) - 0.09 * cos(2 * om)) / 3600;
    const eps = 23.4392911 - 0.0130042 * T + deps, D = J - 2451545, Tu = D / 36525;
    const gst = 280.46061837 + 360.98564736629 * D + 0.000387933 * Tu * Tu + dpsi * cos(eps);
    return { J, T, eps, dpsi, gst };
  }
  function eq(lam, bet, eps) {
    const ra = Math.atan2(sin(lam) * cos(eps) - Math.tan(bet * R) * sin(eps), cos(lam)) / R;
    return [ra, Math.asin(sin(bet) * cos(eps) + cos(bet) * sin(eps) * sin(lam)) / R];
  }
  function sunEq(f) {
    const T = f.T, M = 357.52911 + 35999.05029 * T - 0.0001537 * T * T, e = 0.016708634 - 0.000042037 * T;
    const C = (1.914602 - 0.004817 * T) * sin(M) + (0.019993 - 0.000101 * T) * sin(2 * M) + 0.000289 * sin(3 * M);
    const lon = 280.46646 + 36000.76983 * T + 0.0003032 * T * T + C, r = 1.000001018 * (1 - e * e) / (1 + e * cos(M + C));
    const lam = lon - 0.00569 / r + f.dpsi, q = eq(lam, 0, f.eps);
    return { ra: q[0], dec: q[1], lam, r };
  }
  // D, M, M', F, sin (1e-6 deg), cos (1e-3 km): the largest terms of ELP as printed by Meeus
  const LR = [[0,0,1,0,6288774,-20905355],[2,0,-1,0,1274027,-3699111],[2,0,0,0,658314,-2955968],[0,0,2,0,213618,-569925],[0,1,0,0,-185116,48888],[0,0,0,2,-114332,-3149],[2,0,-2,0,58793,246158],[2,-1,-1,0,57066,-152138],[2,0,1,0,53322,-170733],[2,-1,0,0,45758,-204586],[0,1,-1,0,-40923,-129620],[1,0,0,0,-34720,108743],[0,1,1,0,-30383,104755],[2,0,0,-2,15327,10321],[0,0,1,2,-12528,0],[0,0,1,-2,10980,79661],[4,0,-1,0,10675,-34782],[0,0,3,0,10034,-23210],[4,0,-2,0,8548,-21636],[2,1,-1,0,-7888,24208],[2,1,0,0,-6766,30824],[1,0,-1,0,-5163,-8379],[1,1,0,0,4987,-16675],[2,-1,1,0,4036,-12831],[2,0,2,0,3994,-10445],[4,0,0,0,3861,-11650],[2,0,-3,0,3665,14403],[0,1,-2,0,-2689,-7003],[2,0,-1,2,-2602,0],[2,-1,-2,0,2390,10056],[1,0,1,0,-2348,6322],[2,-2,0,0,2236,-9884]];
  const B = [[0,0,0,1,5128122],[0,0,1,1,280602],[0,0,1,-1,277693],[2,0,0,-1,173237],[2,0,-1,1,55413],[2,0,-1,-1,46271],[2,0,0,1,32573],[0,0,2,1,17198],[2,0,1,-1,9266],[0,0,2,-1,8822],[2,-1,0,-1,8216],[2,0,-2,-1,4324],[2,0,1,1,4200],[2,1,0,-1,-3359],[2,-1,-1,1,2463],[2,-1,0,1,2211],[2,-1,-1,-1,2065],[0,1,-1,-1,-1870],[4,0,-1,-1,1828],[0,1,0,1,-1794],[0,0,0,3,-1749],[0,1,-1,1,-1565],[1,0,0,1,-1491],[0,1,1,1,-1475],[0,1,1,-1,-1410],[0,1,0,-1,-1344],[1,0,0,-1,-1335],[0,0,3,1,1107],[4,0,0,-1,1021]];
  function moonEq(f) {
    const T = f.T, T2 = T * T, Lp = 218.3164477 + 481267.88123421 * T - 0.0015786 * T2, D = 297.8501921 + 445267.1114034 * T - 0.0018819 * T2;
    const M = 357.5291092 + 35999.0502909 * T, Mp = 134.9633964 + 477198.8675055 * T + 0.0087414 * T2, F = 93.272095 + 483202.0175233 * T - 0.0036539 * T2;
    const E = 1 - 0.002516 * T, A1 = 119.75 + 131.849 * T, A2 = 53.09 + 479264.29 * T;
    let l = 3958 * sin(A1) + 1962 * sin(Lp - F) + 318 * sin(A2), b = -2235 * sin(Lp) + 382 * sin(313.45 + 481266.484 * T) + 127 * sin(Lp - Mp) - 115 * sin(Lp + Mp), r = 0;
    for (const t of LR) { const a = t[0] * D + t[1] * M + t[2] * Mp + t[3] * F, k = Math.pow(E, Math.abs(t[1])); l += t[4] * k * sin(a); r += t[5] * k * cos(a); }
    for (const t of B) b += t[4] * Math.pow(E, Math.abs(t[1])) * sin(t[0] * D + t[1] * M + t[2] * Mp + t[3] * F);
    const lam = Lp + l / 1e6 + f.dpsi, bet = b / 1e6, q = eq(lam, bet, f.eps);
    return { ra: q[0], dec: q[1], lam, bet, r: 385000.56 + r / 1000 };
  }
  // hour angle and declination -> true azimuth (from north, clockwise) and elevation without air
  function hor(ra, dec, f, lat, lon) {
    const H = f.gst + lon - ra, x = cos(H) * cos(dec), y = sin(H) * cos(dec), z = sin(dec);
    return { az: mod(Math.atan2(-y, z * cos(lat) - x * sin(lat)) / R, 360), el: Math.asin(z * sin(lat) + x * cos(lat)) / R, H };
  }
  // bending of light near the horizon (Saemundsson), for cold dense air at the coast: +7 percent
  const K = 1.07;
  function bend(h) { return h > -2 ? K * 1.02 / Math.tan((h + 10.3 / (h + 5.11)) * R) / 60 : bend(-1.999) * Math.max(0, (h + 6) / 4); }
  function sun(ms, lat, lon) {
    const f = frame(ms), s = sunEq(f), h = hor(s.ra, s.dec, f, lat, lon); h.el -= 0.00244 * cos(h.el);
    return { az: h.az, true: h.el, el: h.el + bend(h.el), rad: 0.26656 / s.r, dec: s.dec };
  }
  function moon(ms, lat, lon) {
    const f = frame(ms), s = sunEq(f), m = moonEq(f), h = hor(m.ra, m.dec, f, lat, lon), hs = hor(s.ra, s.dec, f, lat, lon);
    const par = Math.asin(6378.14 / m.r) / R * 0.9969; h.el -= par * cos(h.el);
    const el = cos(m.bet) * cos(m.lam - s.lam), elong = Math.acos(el) / R, i = Math.atan2(149597870.7 * s.r * sin(elong), m.r - 149597870.7 * s.r * el) / R;
    // direction from the moon to the sun on the sky, clockwise from up, as seen by the eye
    const a1 = h.az, e1 = h.el, a2 = hs.az, e2 = hs.el;
    const limb = Math.atan2(cos(e2) * sin(a2 - a1), sin(e2) * cos(e1) - cos(e2) * sin(e1) * cos(a2 - a1)) / R;
    return { az: h.az, true: h.el, el: h.el + bend(h.el), phase: i, lit: (1 + cos(i)) / 2, limb, rad: 358473400 / m.r / 3600 };
  }
  // stars: J2000 catalogue places moved to today by precession, returned as a rotation to the local frame
  function starFrame(ms, lat, lon) {
    const f = frame(ms), T = f.T, z1 = 0.6406161 * T, z2 = 0.6406161 * T, th = 0.556753 * T;
    return { f, z1, z2, th, lat, lon };
  }
  function star(ra, dec, s) {
    const A = cos(dec) * sin(ra + s.z1), Bb = cos(s.th) * cos(dec) * cos(ra + s.z1) - sin(s.th) * sin(dec), C = sin(s.th) * cos(dec) * cos(ra + s.z1) + cos(s.th) * sin(dec);
    const h = hor(Math.atan2(A, Bb) / R + s.z2, Math.asin(C) / R, s.f, s.lat, s.lon); return [h.az, h.el + bend(h.el)];
  }
  root.Astro = { sun, moon, star, starFrame, bend, mod };
})(typeof window !== 'undefined' ? window : globalThis);
