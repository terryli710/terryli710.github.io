/* Draws the view. Light comes from three tables: a computed clear sky (sky, haze, direct sun),
   and a baked panorama of the real terrain. Everything is in cd/m2 until the last line. */
(function (root) {
const NE = 72, NA = 36, NS = 66, R = Math.PI / 180;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mix = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
function unpack(s) { const b = atob(s), n = b.length / 2, o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = (b.charCodeAt(2 * i) | b.charCodeAt(2 * i + 1) << 8) / 65535 * 42 - 24; return o; }
const sIdx = s => clamp(s <= 5 ? (s + 19) * 2 : 48 + (s - 5) / 2.35, 0, NS - 1.001);

const COMMON = `#version 300 es
precision highp float; precision highp sampler3D; precision highp sampler2DArray;
uniform vec2 uRes; uniform float uDpp, uAz, uHor, uTime;
uniform vec3 uSun, uMoon; /* azimuth, apparent elevation, strength */
uniform sampler3D tSky, tAer; uniform sampler2D tNoise; uniform sampler2D tDir;
uniform float uSk, uMk; uniform vec3 uAir;
const float PI = 3.14159265, RAD = PI / 180.;
float sat(float x) { return clamp(x, 0., 1.); } vec3 sat(vec3 x) { return clamp(x, 0., 1.); }
float wrap(float a) { return mod(a + 540., 360.) - 180.; }
float below(float s) { return s < -19. ? exp2((s + 19.) * 1.8) : 1.; }
vec3 clear1(float el, float rho, float k) {
  float v = sqrt(max(el + 1.6, 0.) / 91.6) * 71., u = pow(abs(rho) / 180., .66667) * 35.;
  return exp2(texture(tSky, vec3((u + .5) / 36., (v + .5) / 72., (k + .5) / 66.)).rgb);
}
vec3 clearSky(float el, float az) {
  vec3 c = clear1(el, wrap(az - uSun.x), uSk) * uSun.z;
  if (uMoon.z > 0.) c += clear1(el, wrap(az - uMoon.x), uMk) * uMoon.z * vec3(1.04, 1., .93);
  return c + uAir * (1. + .6 * exp(-max(el, 0.) / 14.));
}
vec3 sunAt(float hkm, float el) { /* direct light at a height, lux */
  float i = el < 2. ? (el + 3.) * 20. : 100. + (el - 2.) / .75; if (i < 0.) return vec3(0);
  float h = hkm < .3 ? hkm / .3 : hkm < .7 ? 1. + (hkm - .3) / .4 : hkm < 1.5 ? 2. + (hkm - .7) / .8 : hkm < 3.5 ? 3. + (hkm - 1.5) / 2. : 4. + (hkm - 3.5) / 4.5;
  return exp2(texture(tDir, vec2((min(h, 5.) + .5) / 6., (min(i, 159.) + .5) / 160.)).rgb) - exp2(-23.9);
}
float n2(vec2 p) { return texture(tNoise, p / 256.).r; }
float soft(vec2 p) { vec2 i = floor(p - .5) + .5, f = p - i; f = f * f * f * (f * (f * 6. - 15.) + 10.); return texture(tNoise, (i + f) / 256.).r; }
float fbm(vec2 p) { float a = .5, s = 0.; for (int i = 0; i < 5; i++) { s += a * n2(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 17.3; a *= .5; } return s / .97; }
`;

const AURORA = COMMON + `
uniform sampler2D tOval; uniform float uAur; out vec4 o;
/* where the forecast puts the light is real; the folds inside each arc are drawn by noise */
float oval(float lat, float lon) { return texture(tOval, vec2((lon + .5) / 41., (lat - 60. + .5) / 21.)).r; }
void main() {
  float el = (gl_FragCoord.y - uHor) * uDpp, az = uAz + (gl_FragCoord.x - .5 * uRes.x) * uDpp;
  if (el < -4.) { o = vec4(0); return; } el = max(el, .15);
  float se = sin(el * RAD), ce = cos(el * RAD), sa = sin(az * RAD), ca = cos(az * RAD);
  vec3 s = vec3(0); float jit = fract(52.98 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584))));
  const int N = 64; float dl = 0., prev = 0.;
  for (int i = 0; i <= N; i++) {
    float q = (float(i) + jit) / float(N), h = 95. + 165. * q * sqrt(q);
    float d = -6371. * se + sqrt(6371. * 6371. * se * se + 2. * 6371. * h + h * h);
    if (i == 0) { prev = d; continue; } dl = d - prev; prev = d;
    float g = d * ce, x = g * sa, y = g * ca - (h - 107.) * .21; /* field lines lean 12 degrees */
    float lat = 69.62 + y / 111.2, lon = 19. + x / (111.2 * cos(min(lat, 80.) * RAD));
    float p = oval(clamp(lat, 60., 80.), clamp(lon, 0., 40.)); if (p < .01) continue;
    float t = uTime * .55, w1 = soft(vec2(x * .0055 + t * .006, 3.5 + t * .010)) - .5, w2 = soft(vec2(x * .024 - t * .012, 40. + y * .004 + t * .008)) - .5, w3 = soft(vec2(x * .085 + t * .03, 80. + t * .02)) - .5;
    float ph = (y + 150. * w1 + 46. * w2 + 7. * w3 + .10 * x) / 150.;
    float c = abs(fract(ph) - .5), id = floor(ph);
    float sheet = exp(-pow(c * 150. / 7., 2.)) + .10 * exp(-pow(c * 150. / 34., 2.));
    float amp = smoothstep(.12, .62, soft(vec2(id * 37.1 + x * .0045 + t * .010, id * 11.7 + 5.))); amp *= amp;
    float ray = .80 + .42 * soft(vec2(x * .16 + 5. * w3 + t * .05, id * 9. + 3.)) * (.6 + .8 * soft(vec2(x * .45 + t * .08, id * 5. + 9.)));
    float k = p * sheet * amp * dl, low = smoothstep(101., 106., h);
    s += k * ray * low * exp(-(h - 108.) / 26.) * vec3(.30, 1., .24);
    s += k * .016 * smoothstep(170., 240., h) * vec3(1., .16, .14);
    s += k * ray * amp * p * .0035 * exp(-pow((h - 100.) / 3.5, 2.)) * vec3(.85, .22, .95);
    s += p * dl * .008 * low * exp(-(h - 108.) / 30.) * vec3(.28, 1., .32); /* diffuse glow */
  }
  float am = 1. / (se + .15 * pow(el + 3.9, -1.25)); /* air mass */
  o = vec4(s * uAur * exp(-vec3(.05, .10, .18) * am * 1.1), 1);
}`;

const CLOUD = COMMON + `
uniform vec3 uCov; uniform float uAll; uniform vec2 uWind; uniform vec3 uAmb, uLamp; out vec4 o;
float hg(float c, float g) { return (1. - g * g) / (4. * PI * pow(1. + g * g - 2. * g * c, 1.5)); }
void layer(inout vec4 a, float el, float az, float H, float cov, float scale, float str, float ang, float thick) {
  if (cov < .02) return; float se = sin(el * RAD), ce = cos(el * RAD);
  float d = -6371. * se + sqrt(6371. * 6371. * se * se + 2. * 6371. * H + H * H), g = d * ce;
  vec2 p = vec2(g * sin(az * RAD), g * cos(az * RAD)) - uWind * uTime / 1000. * (H > 5. ? 2.2 : 1.); float c = cos(ang), s = sin(ang);
  vec2 q = mat2(c, s, -s, c) * p; q.x /= str;
  q += (vec2(n2(q * .7 / scale + 3.), n2(q * .7 / scale + 71.)) - .5) * scale * .9;
  float n = fbm(q / scale * 2.2 + H * 31.), n0 = fbm(q / scale * 2.2 + H * 31. + vec2(.35, .2)), th = mix(.80, .16, pow(cov, .85));
  float m = smoothstep(th - .05, th + .24, n) ; m = mix(m, .82 + .18 * m, smoothstep(.86, 1., cov));
  float tau = m * thick; float op = 1. - exp(-tau * (1. + .10 / (se + .10)));
  op *= exp(-d / mix(260., 1500., uAll));
  float ps = cos((az - uSun.x) * RAD) * ce * cos(uSun.y * RAD) + se * sin(uSun.y * RAD);
  vec3 E = sunAt(min(H + .6, 8.), uSun.y) * uSun.z;
  if (H > 5.) E = mix(vec3(dot(E, vec3(.25, .5, .25))), E, mix(1., .5, smoothstep(-2., .5, uSun.y))) * mix(1., .55, smoothstep(-2., .5, uSun.y));
  float under = H > 5. ? smoothstep(9., -1., uSun.y) : smoothstep(1.2, -1.6, uSun.y); /* low sun reaches the underside */
  float relief = sat(.5 + 2.2 * (n - n0));
  vec3 L = uAmb * mix(.80 - .42 * m * smoothstep(1.5, 5., thick), .92, uAll) * mix(.75 + .5 * relief, .90 + .2 * relief, uAll)
         + E * (1. - .88 * uAll) * (hg(ps, .72) * exp(-tau * 1.1) * .9 + (H > 5. ? .035 + .05 * under : .016 + .069 * under) * exp(-tau * .35) * (.5 + relief));
  L += uLamp * (H < 5. ? 1. : .2);
  float haze = 1. - exp(-d / 95.); L = mix(L, mix(clearSky(max(el, .6), az), uAmb * .72, uAll), haze * .75);
  a.rgb = mix(a.rgb, L * op, 0.) + vec3(0.); a = vec4(L * op + a.rgb * (1. - op), op + a.a * (1. - op));
}
void main() {
  float el = (gl_FragCoord.y - uHor) * uDpp, az = uAz + (gl_FragCoord.x - .5 * uRes.x) * uDpp; vec4 a = vec4(0);
  if (el < -4.) { o = a; return; } if (el < 1.2) el = .14 + 1.06 * exp((el - 1.2) / 1.06);
  layer(a, el, az, 7.5, uCov.z, 34., 3.2, .7, .75);
  layer(a, el, az, 3.0, uCov.y, 15., 1.5, .35, 2.6);
  layer(a, el, az, 1.1, uCov.x, 8., 1.25, .1, 5.);
  o = a;
}`;

const MAIN = COMMON + `
uniform sampler2DArray tN, tD, tS; uniform sampler2D tG, tCl, tAu, tF; uniform highp sampler2D tR; uniform vec4 uNear;
uniform vec4 uGrid; /* degrees per texel, top, bottom, columns */ uniform vec2 uTile; /* tile width, count */
uniform vec3 uSH[9], uMH[9]; uniform vec3 uFlat; uniform float uExp, uLampOn, uLampE, uSnow, uGreen, uFresh, uWet, uVis, uCovAll, uDark;
uniform vec3 uFog; uniform float uSeen; uniform vec4 uDisc; /* sun radius, squash, visible part, glare */ uniform vec4 uMd; /* moon radius, phase, limb, on */
uniform float uHasCl, uHasAu, uWindS, uSeaside, uShade; out vec4 o;
vec4 tap(sampler2DArray t, vec2 c) { /* bilinear across tiles: c in texels */
  float x = mod(c.x, uGrid.w), k = floor(x / uTile.x); vec2 s = vec2(textureSize(t, 0).xy);
  return texture(t, vec3((x - k * uTile.x + 2.) / s.x, c.y / s.y, k));
}
vec4 raw(vec2 c) { float x = mod(c.x, uGrid.w), k = floor(x / uTile.x); return texelFetch(tD, ivec3(int(x - k * uTile.x) + 2, clamp(int(c.y), 0, textureSize(tD, 0).y - 1), int(k)), 0); }
float ridgeAt(float i) { i = mod(i, uGrid.w); return texelFetch(tR, ivec2(int(mod(i, 3600.)), int(i / 3600.)), 0).r; }
vec3 sh(vec3 c[9], vec3 n) { return max(vec3(0), c[0] + c[1] * n.y + c[2] * n.z + c[3] * n.x + c[4] * n.x * n.y + c[5] * n.y * n.z + c[6] * (3. * n.z * n.z - 1.) + c[7] * n.x * n.z + c[8] * (n.x * n.x - n.y * n.y)); }
vec3 turn(vec3 n, float rho) { float c = cos(rho * RAD), s = sin(rho * RAD); /* n: right, towards viewer, up -> x to the light, y right of it, z up */
  vec2 f = vec2(c, s), r = vec2(-s, c), h = r * n.x - f * n.y; return vec3(h, n.z); }
float shade(vec2 c, float rho, float el) { /* is the light above the ridge, seen from that point */
  float k = clamp((-rho + 60.) / 15., 0., 7.999), i = floor(k), f = k - i; vec2 s = vec2(textureSize(tS, 0).xy); vec2 u = vec2(fract(c.x / uGrid.w), c.y / 3. / s.y);
  float a = texture(tS, vec3(u, floor(i / 3.)))[int(mod(i, 3.))], b = texture(tS, vec3(u, floor((i + 1.) / 3.)))[int(mod(i + 1., 3.))];
  return smoothstep(-.32, .32, el - (mix(a, b, f) * 25.5 - 3.));
}
vec3 haze(float d, float rho, float k) { /* light scattered on the way, d in km */
  float i = d < 2. ? 0. : d < 6. ? (d - 2.) / 4. : d < 14. ? 1. + (d - 6.) / 8. : d < 30. ? 2. + (d - 14.) / 16. : d < 60. ? 3. + (d - 30.) / 30. : 4. + min((d - 60.) / 50., 1.);
  vec3 a = exp2(texture(tAer, vec3((i + .5) / 6., (abs(rho) / 180. * 11. + .5) / 12., (k + .5) / 66.)).rgb); return a * min(1., d / 2.);
}
const vec3 BETA = vec3(.0062, .0125, .0275) + .026;
vec3 skyAll(float el, float az, vec2 uv) { vec3 c = clearSky(el, az); if (uHasAu > 0.) c += texture(tAu, uv).rgb; if (uHasCl > 0.) { vec4 q = texture(tCl, uv); c = c * (1. - q.a) + q.rgb; } return c; }
vec3 lampCol(vec2 c) { float h = n2(floor(c * uGrid.x * 9.) * 7.31); return h < .60 ? vec3(1., .74, .42) : h < .80 ? vec3(1., .64, .28) : vec3(1., .92, .80); }

void main() {
  vec2 fc = gl_FragCoord.xy; float el = (fc.y - uHor) * uDpp, az = uAz + (fc.x - .5 * uRes.x) * uDpp; vec2 uv = fc / uRes;
  float rho = wrap(az - uSun.x), rm = wrap(az - uMoon.x);
  vec2 c = vec2(mod(az, 360.) / uGrid.x, (uGrid.y - el) / uGrid.x);
  float land = 0., water = 0.; vec4 q = vec4(0);
  if (c.y > .5) { vec2 b = c - .5, f = fract(b); vec2 i = floor(b);
    vec4 a00 = raw(i), a10 = raw(i + vec2(1, 0)), a01 = raw(i + vec2(0, 1)), a11 = raw(i + vec2(1, 1));
    vec4 w = vec4((1. - f.x) * (1. - f.y), f.x * (1. - f.y), (1. - f.x) * f.y, f.x * f.y), m = step(.002, vec4(a00.r, a10.r, a01.r, a11.r));
    vec4 bb = vec4(a00.b, a10.b, a01.b, a11.b) * 255., wb = step(127.5, bb); bb = (bb - 128. * wb) / 127.; a00.b = bb.x; a10.b = bb.y; a01.b = bb.z; a11.b = bb.w;
    land = dot(w, m); if (land > 0.) { water = dot(w * m, wb) / land; w *= m; w /= land; q = a00 * w.x + a10 * w.y + a01 * w.z + a11 * w.w; } }
  float eh = c.y > uGrid.z ? 1. : 0.; if (eh > 0.) land = 1.;
  else { /* the outer ridge has its own fine line: the edge is smooth at every size */
    float rx = c.x - .5, r0 = floor(rx), cut = mix(ridgeAt(r0), ridgeAt(r0 + 1.), rx - r0); cut = sat((cut - el) / uDpp + .5);
    if (cut > 0. && land <= 0.) for (int k = 0; k < 4 && land <= 0.; k++) { q = raw(vec2(floor(c.x), max(floor(c.y), 0.) + float(k))); if (q.r > .002) { land = 1.; float b = q.b * 255., wb = step(127.5, b); q.b = (b - 128. * wb) / 127.; water = wb; } }
    land = land > 0. ? cut : 0.; }
  vec3 L = vec3(0);
  if (land < 1.) { L = clearSky(el, az);
    if (uHasAu > 0.) L += texture(tAu, uv).rgb;
    /* the disc of the sun, flattened by the air near the horizon */
    vec2 ds = vec2(rho * cos(el * RAD), (el - uSun.y) / uDisc.y); float r = length(ds) / uDisc.x;
    if (r < 1.4 && uCovAll < .97) { float aa = uDpp / uDisc.x; L += sunAt(.7, uSun.y) * uSun.z * 14600. * (1. - smoothstep(.45, .93, uCovAll)) * (1. - smoothstep(1. - aa, 1. + aa, r)) * (.55 + .45 * sqrt(max(0., 1. - r * r))); }
    if (uMd.w > 0.) { vec2 dm = vec2(rm * cos(el * RAD), el - uMoon.y) / uMd.x; float rr = length(dm);
      if (rr < 1.2) { float aa = uDpp / uMd.x; vec2 t = vec2(sin(uMd.z), cos(uMd.z)); vec2 p = vec2(dot(dm, vec2(t.y, -t.x)), dot(dm, t)); /* p.y towards the sun */
        float z = sqrt(max(0., 1. - dot(p, p))), li = p.y * sin(uMd.y) + z * cos(uMd.y); float lit = smoothstep(-.02, .10, li) * (.55 + .45 * pow(max(li, 0.), .4));
        float mare = .86 + .28 * (n2(dm * 1.6 + 200.) - .5); float face = 1. - smoothstep(1. - aa, 1. + aa, rr); vec3 tr = sunAt(.7, uMoon.y) / 95000.;
        L = L + face * tr * (lit * 2400. * mare + 1.5 * max(0., -cos(uMd.y))); } }
    if (uHasCl > 0.) { vec4 k = texture(tCl, uv); L = L * (1. - k.a) + k.rgb; }
    float e0 = max(el, 0.); L = mix(L, uFog, uWet * (1. - exp(-(3.9 / uVis) * 2.2 / (sin(e0 * RAD) + .06)))); }
  if (land > 0.) {
    float d = q.r > 0. ? 2. * exp2((q.r * 255. - 1.) / 254. * log2(55000.)) : 6.; vec4 F = eh > 0. ? texture(tF, vec2(fract(az / 360.), (uNear.y - el) / uNear.x / uNear.z)) : vec4(0); if (eh > 0.) d = 2. * exp2(F.b * log2(55000.)); float km = d / 1000.;
    vec4 N = eh > 0. ? vec4(F.rg, 0., 1.) : tap(tN, c); vec3 n = vec3(N.rg * 2. - 1.00392, 0.); n.z = sqrt(max(.02, 1. - dot(n.xy, n.xy)));
    if (eh > 0.) q.g = .594; float h = q.g * q.g * 1900., tree = N.b * (1. - water);
    float flatd = min(d, 10. / tan(max(-el, .05) * RAD)); vec2 wp = flatd * vec2(sin(az * RAD), cos(az * RAD));
    vec2 gp = c * uGrid.x; /* degrees, for texture that belongs to the picture */
    float lake = step(2., h); water *= 1. - lake * uFresh; /* frozen and snowed over in winter */
    if (water > .5) n = vec3(0, 0, 1); bool wt = water > .001, dr = water < .999; vec3 LW = vec3(0), LD = vec3(0);
    float near = smoothstep(260., 25., d);
    if (near > 0. && dr) { vec2 w2 = mat2(.92, .39, -.39, .92) * wp; vec2 s = vec2(.10, .30);
      float a0 = fbm(w2 * s), a1 = fbm(w2 * s + vec2(.5, 0)), a2 = fbm(w2 * s + vec2(0, .5)); vec2 gr = vec2(a1 - a0, a2 - a0) * near * .30;
      n = normalize(n + vec3(gr.x * cos(az * RAD) - gr.y * sin(az * RAD), -(gr.x * sin(az * RAD) + gr.y * cos(az * RAD)), 0.)); }
    vec3 ns = turn(n, rho), nm = turn(n, rm);
    vec3 sd = vec3(cos(uSun.y * RAD), 0., sin(uSun.y * RAD)), md = vec3(cos(uMoon.y * RAD), 0., sin(uMoon.y * RAD));
    float sh0 = eh > 0. ? uSeen : mix(uSeen, shade(c, rho, uSun.y), uShade * (1. - smoothstep(700., 220., d)));
    vec3 Es = sunAt(h / 1000., uSun.y) * uSun.z * sh0 * (1. - .97 * smoothstep(.55, .95, uCovAll));
    vec3 Em = uMoon.z > 0. ? sunAt(h / 1000., uMoon.y) * uMoon.z * (1. - .97 * uCovAll) * vec3(1.04, 1., .93) : vec3(0);
    float cs = max(0., dot(ns, sd)), cm = max(0., dot(nm, md));
    vec3 E = Es * cs + Em * cm + sh(uSH, ns) + sh(uMH, nm) + uFlat * (.55 + .45 * n.z) + uAir * PI * (1. + 1.7 * uLampOn / 3.);
    if (dr) {
      float nr = smoothstep(420., 200., d), md = smoothstep(1500., 700., d) * (1. - nr); vec2 wn = 10. / tan(max(-el, 1.1) * RAD) * vec2(sin(az * RAD), cos(az * RAD)); float t = (n2(gp * vec2(256. * 48. / 360., 34.)) - .5) * (1. - nr), t2 = (nr < 1. ? fbm(gp * vec2(256. * 6. / 360., 9.)) * (1. - nr - md) : 0.) + (nr > 0. ? fbm(wn * .21 + 7.) * nr : 0.) + (md > 0. ? fbm(gp * vec2(256. * 2. / 360., 4.) + 3.) * md : 0.) - .5; t *= 1. - md;
      float line = uSnow + 330. * (1. + 1.2 * nr) * t2 + 24. * t, sn = smoothstep(line - 60., line + 110., h) * smoothstep(.50, .72, n.z + .22 * t2 + (uSnow < 1. ? .06 : 0.));
      vec3 snow = vec3(.80, .845, .90) - .05 * vec3(1., .8, .6) * t2;
      vec3 rock = mix(vec3(.15, .145, .14), vec3(.21, .20, .185), t + .5), heath = mix(vec3(.135, .115, .07), vec3(.085, .115, .045), uGreen) * (.8 + .5 * (t + .5));
      vec3 bare = mix(heath, rock, max(smoothstep(.93, .74, n.z), smoothstep(380., 900., h) * .85));
      vec3 wood = mix(vec3(.060, .050, .042), vec3(.040, .070, .022), uGreen) * (.65 + .8 * (t + .5));
      wood = mix(wood, vec3(.30, .31, .33), sn * (.18 + .30 * uFresh) * (.6 + .8 * (t2 + .5)));
      vec3 al = mix(bare, snow, sn); al = mix(al, wood, smoothstep(.25, .75, tree + .55 * t + .35 * t2) * (sn > .5 ? .88 : 1.));
      /* snow sends light forward when the sun is low in front */
      vec3 v = vec3(-cos(rho * RAD), -sin(rho * RAD), 0.); float fw = pow(sat(dot(-v, vec3(1, 0, 0))), 6.) * sn * (1. - tree);
      vec3 G = al / PI * E + al / PI * Es * cs * fw * .55;
      float gw = texture(tG, vec2(fract(c.x / uGrid.w), c.y / uGrid.z)).r; G += gw * gw * uLampOn * al * vec3(1.35, .72, .28) * .0013; LD = G; }
    if (wt) {
      /* sea or lake: mirror of the sky, broken by waves whose steepness follows the wind (Cox and Munk) */
      float dep = max(-el, .12), s2 = .0025 + .0048 * uWindS; float up = dep + 26. * s2 / (.03 + s2) * 1.; vec2 pw = vec2(az * 60. / max(dep, .4), 900. / dep);
      float rip = uSeaside > 0. ? (n2(vec2(az * 3.2 * (6. / (dep + 1.)), 140. / (dep + .5)) + uTime * vec2(.05, .5)) - .5) * smoothstep(.3, 3., dep) : 0.;
      float ce = max(sin(dep * RAD), .03) + .55 * sqrt(s2); float F = .02 + .98 * pow(1. - min(ce, 1.), 5.) ; F *= .72;
      float re = max(dep + 100. * sqrt(s2) * (.8 + rip * 2.2), 1.5);
      vec3 m = clearSky(re, az) * .6 + clearSky(re * 2.2 + 2., az) * .4; vec2 mu = vec2(uv.x, (uHor + re / uDpp) / uRes.y);
      if (uHasAu > 0.) m += textureLod(tAu, vec2(mu.x, min(mu.y, .98)), 0.).rgb * .45 * smoothstep(1.3, .8, mu.y); if (uHasCl > 0.) { vec4 k = texture(tCl, mu); m = m * (1. - k.a) + k.rgb; }
      vec3 G = F * m + (1. - F) * vec3(.0035, .010, .013) * (E + 0.);
      /* glitter */
      vec3 V = vec3(-cos(rho * RAD) * cos(dep * RAD), -sin(rho * RAD) * cos(dep * RAD), sin(dep * RAD)), H = normalize(V + sd);
      float ws = s2 + .004, p = exp(-(H.x * H.x + H.y * H.y) / (H.z * H.z) / (2. * ws)) / (2. * PI * ws), Fh = .02 + .98 * pow(1. - max(dot(V, H), 0.), 5.);
      float vis = sat(sin(max(uSun.y, 0.) * RAD) / .05 + .25); float gl = Fh * p / (4. * max(V.z, .035) * pow(H.z, 4.)); float sp = .35 + 1.3 * soft(vec2(az * 256. * 37. / 360., 900. / dep) + uTime * .02); G += Es * gl * vis * .5 * sp;
      if (uMoon.z > 0.) { vec3 Vm = vec3(-cos(rm * RAD) * cos(dep * RAD), -sin(rm * RAD) * cos(dep * RAD), sin(dep * RAD)); H = normalize(Vm + md); p = exp(-(H.x * H.x + H.y * H.y) / (H.z * H.z) / (2. * ws)) / (2. * PI * ws); G += Em * (.02 + .98 * pow(1. - max(dot(Vm, H), 0.), 5.)) * p / (4. * max(Vm.z, .035) * pow(H.z, 4.)) * .55; }
      LW = G; }
    L = mix(LD, LW, water);
    vec3 T = exp(-BETA * km); vec3 A = haze(km, rho, uSk) * uSun.z * below(uSun.y); if (uMoon.z > 0.) A += haze(km, rm, uMk) * uMoon.z; A *= .62 * (1. - .75 * uCovAll) * (1. - .62 * smoothstep(-1.8, -.4, uSun.y) * smoothstep(7., 1.5, uSun.y) * smoothstep(75., 20., abs(rho))); A = mix(vec3(dot(A, vec3(.2126, .7152, .0722))) * vec3(.93, .98, 1.16), A, mix(.38, 1., smoothstep(1.5, 5., uSun.y))); A += uFlat / PI * .55 * (1. - T);
    vec3 G2 = L * T + A; G2 = mix(G2, uFog, uWet * (1. - exp(-3.9 / uVis * km)));
    vec3 S = vec3(0); if (land < 1.) { S = clearSky(el, az); if (uHasCl > 0.) { vec4 k = texture(tCl, uv); S = S * (1. - k.a) + k.rgb; } S = mix(S, uFog, uWet * (1. - exp(-(3.9 / uVis) * 2.2 / (sin(max(el, 0.) * RAD) + .06)))); }
    L = mix(S, G2, land);
  }
  /* sun glare inside the eye: small, only where the sun is seen */
  vec2 g = vec2(rho * cos(el * RAD), el - uSun.y); float gr = length(g);
  vec3 sc = sunAt(.7, uSun.y) + 1.; sc = uDisc.w * mix(vec3(1), sc / max(sc.r, max(sc.g, sc.b)), .8); vec3 x = L * uExp + sc * (26. * exp(-gr / .17) + 3.0 * exp(-gr / .6) + .46 * exp(-gr / 2.2) + .05 * exp(-gr / 7.)) * mix(1., .30, land);
  if (uMd.w > 0.) { float mr = length(vec2(rm * cos(el * RAD), el - uMoon.y)); x += uMd.w * vec3(.9, .95, 1.) * (.10 * exp(-mr / .5) + .03 * exp(-mr / 2.6)); }
  /* dim light has less colour for the eye */
  float Y = dot(x, vec3(.2126, .7152, .0722)); x = mix(x, vec3(Y) * vec3(.74, .96, 1.42), uDark);
  x = max(x, 0.); Y = dot(x, vec3(.2126, .7152, .0722)); float yc = Y < 1. ? Y : 1. + log(Y) * .85; float yt = yc * (1. + yc / 110.) / (1. + yc);
  yt = mix(yt, yt * yt * (3. - 2. * yt), .38); vec3 keepc = x / max(Y, 1e-9) * yt; keepc = mix(vec3(yt), keepc, 1.10);
  float over = max(max(keepc.r, keepc.g), keepc.b); if (over > 1.) keepc = mix(vec3(yt), keepc, max(0., (1. - yt) / (over - yt)));
  vec3 pc = x / (1. + x); pc = mix(pc, pc * pc * (3. - 2. * pc), .38); x = sat(mix(pc, max(keepc, 0.), .62));
  x = mix(12.92 * x, 1.055 * pow(x, vec3(1. / 2.4)) - .055, step(.0031308, x));
  /* lamps last, as the eye sees them: small and warm */
  if (land > 0. && uLampOn > 0. && q.b > 0.) { float km = 2. * exp2((q.r * 255. - 1.) / 254. * log2(55000.)) / 1000., a = q.b * q.b * mix(1., .55, water) * exp(-km * .02) * mix(1., exp(-3.9 / uVis * km), uWet); a = 1. - exp(-a * uLampE); x += (1. - x) * a * lampCol(c); }
  x += (fract(52.9829 * fract(dot(fc, vec2(.06711056, .00583715)))) - .5) / 255.;
  o = vec4(x, 1);
}`;

const STARV = `#version 300 es
in vec4 aS; uniform vec2 uRes; uniform float uDpp, uAz, uHor, uPx, uGain; out vec3 vC; out vec2 vP;
void main() { float x = mod(aS.x - uAz + 540., 360.) - 180.; vec2 p = vec2(.5 * uRes.x + x / uDpp, uHor + aS.y / uDpp); vP = p; gl_Position = vec4(p / uRes * 2. - 1., 0, 1);
  if (aS.y < -1.) gl_Position = vec4(2, 2, 0, 1); float am = 1. / (sin(max(aS.y, .1) * .01745) + .06), f = pow(10., -.4 * (aS.z + .16 * am)) * uGain; float s = clamp(1.05 + .62 * pow(f, .36), 1.05, 3.4) * uPx; gl_PointSize = s;
  float b = clamp(aS.w, -.2, 1.8); vC = mix(vec3(.80, .89, 1.), vec3(1., .80, .58), clamp((b + .1) / 1.7, 0., 1.)) * min(1., f / (s * s) * 9.); }`;
const STARF = `#version 300 es
precision highp float; in vec3 vC; in vec2 vP; uniform vec2 uRes; uniform sampler2D tCl; uniform float uHasCl, uHor, uDpp, uAz; uniform highp sampler2DArray tD; uniform vec4 uGrid; uniform vec2 uTile; out vec4 o;
void main() { vec2 q = gl_PointCoord * 2. - 1.; float r = dot(q, q); if (r > 1.) discard; float a = uHasCl > 0. ? 1. - texture(tCl, vP / uRes).a : 1.;
  float el = (vP.y - uHor) * uDpp, x = mod(uAz + (vP.x - .5 * uRes.x) * uDpp, 360.) / uGrid.x, k = floor(x / uTile.x), y = (uGrid.y - el) / uGrid.x;
  if (y > 0. && texelFetch(tD, ivec3(int(x - k * uTile.x) + 2, min(int(y), textureSize(tD, 0).y - 1), int(k)), 0).r > 0.) discard;
  o = vec4(vC * a * exp(-r * 2.2), 0); }`;
const FLAKEV = `#version 300 es
in vec4 aF; uniform vec2 uRes; uniform float uT, uPx, uAmount, uDrift; out float vA;
void main() { float z = aF.z, v = mix(.030, .115, z * z); float y = fract(aF.y - uT * v), x = fract(aF.x + uT * v * uDrift + .012 * sin(uT * .6 + aF.w * 40.) * (1. - .5 * z) + aF.w);
  gl_Position = vec4(x * 2.06 - 1.03, y * 2.06 - 1.03, 0, 1); gl_PointSize = mix(1.5, 5.2, z * z * z) * uPx; vA = mix(.55, .30, z) * step(aF.w, uAmount); if (vA == 0.) gl_Position = vec4(2, 2, 0, 1); }`;
const FLAKEF = `#version 300 es
precision mediump float; in float vA; uniform vec3 uC; out vec4 o; void main() { vec2 q = gl_PointCoord * 2. - 1.; float a = smoothstep(1., .15, dot(q, q)) * vA; o = vec4(uC * a, a); }`;
const QUAD = `#version 300 es
in vec2 aP; void main() { gl_Position = vec4(aP, 0, 1); }`;

function Engine(canvas, view, tex, skyData, stars) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true, powerPreference: 'low-power' }); if (!gl) return null;
  const hdr = gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'); gl.getExtension('OES_texture_float_linear');
  function prog(v, f) { const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h)); gl.attachShader(p, h); }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); const u = {}; const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name.replace('[0]', '')] = gl.getUniformLocation(p, a.name); } return { p, u }; }
  const P = { main: prog(QUAD, MAIN), cloud: prog(QUAD, CLOUD), aur: prog(QUAD, AURORA), star: prog(STARV, STARF), flake: prog(FLAKEV, FLAKEF) };
  const sky = unpack(skyData.sky), aer = unpack(skyData.aer), dir = unpack(skyData.dir);
  const rgba = a => { const n = a.length / 3, o = new Float32Array(n * 4); for (let i = 0; i < n; i++) { o[4 * i] = a[3 * i]; o[4 * i + 1] = a[3 * i + 1]; o[4 * i + 2] = a[3 * i + 2]; } return o; };
  const T = {}; let unit = 0;
  function mk(name, target, filt, wrapS) { const t = gl.createTexture(); T[name] = { t, target, unit: unit++ }; gl.activeTexture(gl.TEXTURE0 + T[name].unit); gl.bindTexture(target, t); gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filt); gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filt); gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrapS || gl.CLAMP_TO_EDGE); gl.texParameteri(target, gl.TEXTURE_WRAP_T, wrapS === gl.REPEAT && name === 'tNoise' ? gl.REPEAT : gl.CLAMP_TO_EDGE); return t; }
  mk('tSky', gl.TEXTURE_3D, gl.LINEAR); gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA16F, NA, NE, NS, 0, gl.RGBA, gl.FLOAT, rgba(sky));
  mk('tAer', gl.TEXTURE_3D, gl.LINEAR); gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA16F, 6, 12, NS, 0, gl.RGBA, gl.FLOAT, rgba(aer));
  mk('tDir', gl.TEXTURE_2D, gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 6, 160, 0, gl.RGBA, gl.FLOAT, rgba(dir));
  { // smooth value noise, always the same
    const n = 256, a = new Float32Array(n * n * 4); let s = 1234567; for (let i = 0; i < n * n; i++) { s = (s * 1664525 + 1013904223) >>> 0; a[4 * i] = (s >>> 8) / 16777216; }
    mk('tNoise', gl.TEXTURE_2D, gl.LINEAR, gl.REPEAT); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, n, n, 0, gl.RGBA, gl.FLOAT, a); }
  mk('tOval', gl.TEXTURE_2D, gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 41, 21, 0, gl.RGBA, gl.FLOAT, new Float32Array(41 * 21 * 4));
  function target(name) { mk(name, gl.TEXTURE_2D, gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 4, 4, 0, gl.RGBA, gl.HALF_FLOAT, null); const f = gl.createFramebuffer(); return { f, w: 4, h: 4, name }; }
  const FC = target('tCl'), FA = target('tAu');
  function size(F, w, h) { if (F.w === w && F.h === h) return; F.w = w; F.h = h; gl.activeTexture(gl.TEXTURE0 + T[F.name].unit); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null); gl.bindFramebuffer(gl.FRAMEBUFFER, F.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, T[F.name].t, 0); F.ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE; }
  const quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const sb = gl.createBuffer(), sd = new Float32Array(stars.length * 4); let starT = 0;
  const fb = gl.createBuffer(), NF = 1400; { const a = new Float32Array(NF * 4); let s = 77; for (let i = 0; i < a.length; i++) { s = (s * 1664525 + 1013904223) >>> 0; a[i] = (s >>> 8) / 16777216; } gl.bindBuffer(gl.ARRAY_BUFFER, fb); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW); }

  // the sky as numbers, for exposure and for soft light on slopes
  function skyAt(el, rho, k) { const v = clamp(Math.sqrt(Math.max(el + 1.6, 0) / 91.6) * 71, 0, 70.999), u = clamp(Math.pow(Math.abs(rho) / 180, 2 / 3) * 35, 0, 34.999); const i = v | 0, j = u | 0, z = k | 0, fv = v - i, fu = u - j, fz = k - z, o = [0, 0, 0];
    for (let c = 0; c < 3; c++) { const g = (a, b, d) => sky[((Math.min(a, NS - 1) * NE + b) * NA + d) * 3 + c]; const h = a => mix(mix(g(a, i, j), g(a, i, j + 1), fu), mix(g(a, i + 1, j), g(a, i + 1, j + 1), fu), fv); o[c] = Math.pow(2, mix(h(z), h(z + 1), fz)); } return o; }
  const SHT = []; // soft light of the clear sky: 9 numbers per colour, plus light sent back by the ground
  for (let k = 0; k < NS; k++) { const co = Array.from({ length: 9 }, () => [0, 0, 0]); let down = [0, 0, 0]; const NEl = 14, NAz = 14;
    for (let a = 0; a < NEl; a++) { const z = (a + .5) / NEl, el = Math.asin(z) / R; for (let b = 0; b < NAz; b++) { const rho = (b + .5) / NAz * 180, L = skyAt(el, rho, k), w = 2 * Math.PI / (NEl * NAz), s = Math.sqrt(1 - z * z), x = s * Math.cos(rho * R);
      const Y = [.282095, 0, .488603 * z, .488603 * x, 0, 0, .315392 * (3 * z * z - 1), 1.092548 * x * z, .546274 * (x * x - (s * s - x * x))];
      for (let q = 0; q < 9; q++) for (let c = 0; c < 3; c++) co[q][c] += L[c] * w * Y[q]; for (let c = 0; c < 3; c++) down[c] += L[c] * w * z; } }
    const Al = [3.141593, 2.094395, 2.094395, 2.094395, .785398, .785398, .785398, .785398, .785398], Kc = [.282095, .488603, .488603, .488603, 1.092548, 1.092548, .315392, 1.092548, .546274];
    for (let q = 0; q < 9; q++) for (let c = 0; c < 3; c++) co[q][c] *= Al[q] * Kc[q];
    for (let c = 0; c < 3; c++) { const g = down[c] * .55; co[0][c] += g * .5; co[2][c] -= g * .5; } // snow below
    SHT.push({ co, down }); }
  function shFor(k, m) { const i = k | 0, f = k - i, a = SHT[i], b = SHT[Math.min(i + 1, NS - 1)], o = new Float32Array(27); // in proportion to the total, which runs over many powers of ten
    const down = [0, 0, 0]; for (let c = 0; c < 3; c++) { const d = Math.exp(mix(Math.log(a.down[c]), Math.log(b.down[c]), f)) * m; down[c] = d; for (let q = 0; q < 9; q++) o[q * 3 + c] = mix(a.co[q][c] / a.down[c], b.co[q][c] / b.down[c], f) * d; } return { o, down }; }
  const lum = c => .2126 * c[0] + .7152 * c[1] + .0722 * c[2];
  const fade = s => s < -19 ? Math.pow(2, (s + 19) * 1.8) : 1;
  function dirAt(el) { const i = clamp(el < 2 ? (el + 3) * 20 : 100 + (el - 2) / .75, 0, 158.99), a = i | 0, f = i - a; return [0, 1, 2].map(c => Math.pow(2, mix(dir[(a * 6 + 2) * 3 + c], dir[((a + 1) * 6 + 2) * 3 + c], f))); }

  const curve = (x, l) => { x = clamp(x, l[0][0], l[l.length - 1][0]); for (let i = 1; i < l.length; i++) if (x <= l[i][0]) return mix(l[i - 1][1], l[i][1], (x - l[i - 1][0]) / (l[i][0] - l[i - 1][0])); };
  const E = { gl, view, ready: false, hdr };
  /* the parts of the horizon come one by one, the one on screen first; the tables of shadows can come after the first picture */
  const im = s => new Promise((ok, no) => { const i = new Image(); i.onload = () => (i.decode ? i.decode().catch(() => { }) : Promise.resolve()).then(() => ok(i)); i.onerror = no; i.src = s; });
  const have = Array(view.tiles).fill(false), room = (name, f, w, W, H, n) => { mk(name, gl.TEXTURE_2D_ARRAY, f, w); gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, W, H, n); };
  const fill = (name, i, k) => { gl.activeTexture(gl.TEXTURE0 + T[name].unit); gl.bindTexture(gl.TEXTURE_2D_ARRAY, T[name].t); gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, k, i.width, i.height, 1, gl.RGBA, gl.UNSIGNED_BYTE, i); };
  E.shadows = 0;
  E.load = async function () {
    const g = await im(tex.g), f = await im(tex.f), w = view.naz / view.tiles + 2 * view.pad;
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    room('tN', gl.LINEAR, undefined, w, view.nel, view.tiles); room('tD', gl.NEAREST, undefined, w, view.nel, view.tiles); room('tS', gl.LINEAR, gl.REPEAT, view.naz / 3, view.nel / 3, 3);
    mk('tG', gl.TEXTURE_2D, gl.LINEAR, gl.REPEAT); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, g); mk('tF', gl.TEXTURE_2D, gl.LINEAR, gl.REPEAT); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, f); mk('tR', gl.TEXTURE_2D, gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, 3600, view.naz / 3600, 0, gl.RED, gl.FLOAT, Float32Array.from(view.skyline));
  };
  E.addPart = async function (k) { const [n, d] = await Promise.all([im(tex.n[k]), im(tex.d[k])]); fill('tN', n, k); fill('tD', d, k); tex.n[k] = tex.d[k] = null; have[k] = true; E.ready = true; };
  E.addShadows = async function () { const s = await Promise.all(tex.s.map(im)); s.forEach((i, k) => fill('tS', i, k)); tex.s = null; E.shadows = 1; };
  /* which quarters of the horizon a view needs, the middle one first */
  E.parts = function (az, fov) { const w = 360 / view.tiles; return [...new Set([az, az - fov / 2 - .1, az + fov / 2 + .1].map(a => Math.floor(Astro.mod(a, 360) / w)))]; };
  E.covers = (az, fov) => E.parts(az, fov).every(k => have[k]);
  E.setOval = function (f) { gl.activeTexture(gl.TEXTURE0 + T.tOval.unit); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 41, 21, gl.RGBA, gl.FLOAT, f); };
  function use(pr, names) { gl.useProgram(pr.p); for (const n in T) if (pr.u[n]) { gl.activeTexture(gl.TEXTURE0 + T[n].unit); gl.bindTexture(T[n].target, T[n].t); gl.uniform1i(pr.u[n], T[n].unit); } }
  function draw(pr) { gl.bindBuffer(gl.ARRAY_BUFFER, quad); const a = gl.getAttribLocation(pr.p, 'aP'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disableVertexAttribArray(a); }
  /* s: sun, moon, az, dpp, hor, time, weather {low, mid, high, wind:[e,n], windS, snowfall, vis, wet}, snowline, green, fresh, aurora */
  E.draw = function (s) {
    if (!E.ready) return; const W = canvas.width, H = canvas.height, w = s.weather, sk = sIdx(s.sun.el), mk_ = sIdx(s.moon.el);
    const moonOn = s.moon.el > -4 && s.moon.lit > .01, ph = Math.abs(s.moon.phase), mr = moonOn ? 2.1e-6 * Math.pow(10, -.4 * (.026 * ph + 4e-9 * ph ** 4)) * smooth(-4, .5, s.moon.el) : 0;
    const sf = fade(s.sun.el), all = 1 - (1 - w.low) * (1 - w.mid * .85) * (1 - w.high * .3);
    const S = shFor(sk, sf), M = shFor(mk_, mr || 1e-30), sunL = dirAt(s.sun.el), sinS = Math.max(0, Math.sin(s.sun.el * R)), glob = [0, 1, 2].map(c => S.down[c] + sunL[c] * sinS * smooth(-.6, .4, s.sun.el) + M.down[c]);
    const lampOn = smooth(.6, -3.2, s.sun.el) ; const gY = lum(glob);
    const air = [1.15e-4, 1.85e-4, 3.0e-4].map(v => v * (1 - .6 * all)); const cityUp = [.0086, .0088, .0094].map(v => v * lampOn * (w.low * .9 + w.mid * .3));
    const grey = c => mix(glob[c], gY * [.95, 1, 1.09][c], mix(.55, .8, smooth(.6, .98, all))), flat = [0, 1, 2].map(c => grey(c) * all * .42 + cityUp[c] * 1.2), amb = [0, 1, 2].map(c => grey(c) / Math.PI * mix(1.0, .62, all));
    const keep = 1 - all * .93, SH = S.o.map(v => v * keep), MH = M.o.map(v => v * keep);
    // the eye: how bright is the view, and how much of that brightness is kept
    let lg = 0, n = 0; for (const e of [3, 9, 18, 32]) for (const a of [0, 18, 36]) { const c = skyAt(e, a, sk).map((v, i) => v * sf + (mr ? skyAt(e, Astro.mod(s.az + a - s.moon.az + 180, 360) - 180, mk_)[i] * mr : 0) + air[i]); const y = mix(lum(c), lum(amb) + lum(cityUp), all * .9); lg += Math.log2(Math.max(y, 1e-6)); n++; }
    const Lr = lg / n, key = curve(Lr, [[-13, .0145], [-9, .066], [-5, .20], [0, .46], [4, .72], [8, .92], [11, 1.05], [13.5, 1.30]]); let ex = key / Math.pow(2, Lr);
    ex = Math.min(ex, 1.75 / (gY * .8 / Math.PI * (1 - .5 * lampOn) + 1e-9)); // snow in full light must not burn out
    E.exposure = ex; const horPx = H * s.hor, dpp = s.dpp;
    const common = (pr, w_, h_, k) => { const u = pr.u; gl.uniform2f(u.uRes, w_, h_); gl.uniform1f(u.uDpp, dpp * k); gl.uniform1f(u.uAz, s.az); gl.uniform1f(u.uHor, horPx / k); gl.uniform1f(u.uTime, s.time);
      gl.uniform3f(u.uSun, s.sun.az, s.sun.el, sf); gl.uniform3f(u.uMoon, s.moon.az, s.moon.el, mr); gl.uniform1f(u.uSk, sk); gl.uniform1f(u.uMk, mk_); gl.uniform3fv(u.uAir, air); };
    gl.disable(gl.BLEND); const dark = smooth(-5.5, -11, s.sun.el), au = hdr && s.aurora > 0 && dark > 0 && all < .97, cl = hdr && all > .02;
    if (au) { const k = 3, w_ = Math.ceil(W / k), h_ = Math.ceil(H / k); size(FA, w_, h_); if (FA.ok) { gl.bindFramebuffer(gl.FRAMEBUFFER, FA.f); gl.viewport(0, 0, w_, h_); use(P.aur); common(P.aur, w_, h_, k); gl.uniform1f(P.aur.u.uAur, s.aurora * dark * 1.15e-5); draw(P.aur); } }
    if (cl) { const k = 2, w_ = Math.ceil(W / k), h_ = Math.ceil(H / k); size(FC, w_, h_); if (FC.ok) { gl.bindFramebuffer(gl.FRAMEBUFFER, FC.f); gl.viewport(0, 0, w_, h_); use(P.cloud); common(P.cloud, w_, h_, k); const u = P.cloud.u; gl.uniform3f(u.uCov, w.low, w.mid, w.high); gl.uniform1f(u.uAll, smooth(.6, .98, all)); gl.uniform2f(u.uWind, w.wind[0], w.wind[1]); gl.uniform3fv(u.uAmb, amb.map((v, i) => v + air[i])); gl.uniform3fv(u.uLamp, cityUp.map(v => v * .5)); draw(P.cloud); } }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H); use(P.main); common(P.main, W, H, 1); const u = P.main.u, V = view;
    gl.uniform4f(u.uGrid, V.res, V.top, V.nel, V.naz); gl.uniform2f(u.uTile, V.naz / V.tiles, V.tiles); gl.uniform4fv(u.uNear, V.near); gl.uniform3fv(u.uSH, SH); gl.uniform3fv(u.uMH, MH); gl.uniform3fv(u.uFlat, flat);
    gl.uniform1f(u.uExp, ex); gl.uniform1f(u.uLampOn, lampOn * 3.0); gl.uniform1f(u.uLampE, lampOn * mix(1.7, 4.6, smooth(-3, -9, s.sun.el)));
    gl.uniform1f(u.uSnow, s.snowline); gl.uniform1f(u.uGreen, s.green); gl.uniform1f(u.uFresh, s.fresh); gl.uniform1f(u.uWet, w.wet); gl.uniform1f(u.uVis, Math.max(w.vis, .3)); gl.uniform1f(u.uCovAll, all); gl.uniform1f(u.uDark, .34 * smooth(-9, -15, s.sun.el));
    gl.uniform3fv(u.uFog, amb.map((v, i) => v * 1.0 + air[i] + cityUp[i] * .5)); gl.uniform1f(u.uWindS, w.windS); gl.uniform1f(u.uHasCl, cl && FC.ok ? 1 : 0); gl.uniform1f(u.uHasAu, au && FA.ok ? 1 : 0); gl.uniform1f(u.uSeaside, V.ground < 30 ? 1 : 0); gl.uniform1f(u.uShade, s.shade == null ? E.shadows : s.shade);
    gl.uniform1f(u.uSeen, s.seen); const e = s.sun.el, sq = clamp(1 - .17 * Math.exp(-(e + .3) / 1.6), .8, 1); gl.uniform4f(u.uDisc, s.sun.rad, sq, 1, s.seen * (1 - smooth(.35, .93, all)) * .9);
    const moonShow = moonOn ? smooth(2, -5, s.sun.el) * (1 - all * .95) * s.moonSeen : 0; gl.uniform4f(u.uMd, s.moon.rad, ph * R, s.moon.limb * R, moonOn ? Math.max(.0001, moonShow * s.moon.lit * smooth(-1, 2, s.moon.el)) : 0); draw(P.main);
    // stars
    const gain = 95 * smooth(-7, -14, s.sun.el) * (1 - .55 * clamp(mr / 2e-6, 0, 1)); if (gain > .3 && all < .97) { if (Math.abs(s.ms - starT) > 20000) { const sunUp = s.sun.el > -19; const F = Astro.starFrame(s.ms, V.lat, V.lon); stars.forEach((q, i) => { const h = Astro.star(q[0], q[1], F); sd[4 * i] = h[0]; sd[4 * i + 1] = h[1]; { const b = h[1] > -1 && sunUp ? lum(skyAt(h[1], Astro.mod(h[0] - s.sun.az + 180, 360) - 180, sk)) * sf * ex : 0; sd[4 * i + 2] = q[2] + 3.2 * Math.log10(1 + (b / .035) ** 2); } sd[4 * i + 3] = q[3]; }); starT = s.ms; }
      use(P.star); const q = P.star.u; gl.uniform2f(q.uRes, W, H); gl.uniform1f(q.uDpp, dpp); gl.uniform1f(q.uAz, s.az); gl.uniform1f(q.uHor, horPx); gl.uniform1f(q.uPx, s.px); gl.uniform1f(q.uGain, gain); gl.uniform1f(q.uHasCl, cl && FC.ok ? 1 : 0); gl.uniform4f(q.uGrid, V.res, V.top, V.nel, V.naz); gl.uniform2f(q.uTile, V.naz / V.tiles, V.tiles);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.bindBuffer(gl.ARRAY_BUFFER, sb); gl.bufferData(gl.ARRAY_BUFFER, sd, gl.DYNAMIC_DRAW); const a = gl.getAttribLocation(P.star.p, 'aS'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 4, gl.FLOAT, false, 0, 0); gl.drawArrays(gl.POINTS, 0, stars.length); gl.disableVertexAttribArray(a); }
    if (w.snowfall > 0) { use(P.flake); const q = P.flake.u; gl.uniform2f(q.uRes, W, H); gl.uniform1f(q.uT, s.time % 100000); gl.uniform1f(q.uPx, s.px); gl.uniform1f(q.uAmount, clamp(.16 + .55 * Math.sqrt(w.snowfall), 0, 1)); gl.uniform1f(q.uDrift, clamp(w.windS / 7, 0, 1.6)); const c = amb.map((v, i) => 1 - Math.exp(-(v * 1.5 + cityUp[i]) * ex * 1.25)).map(v => Math.pow(v, 1 / 2.2)); gl.uniform3fv(q.uC, c.map(v => clamp(v * 1.12 + .05, 0, 1)));
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.bindBuffer(gl.ARRAY_BUFFER, fb); const a = gl.getAttribLocation(P.flake.p, 'aF'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 4, gl.FLOAT, false, 0, 0); gl.drawArrays(gl.POINTS, 0, NF); gl.disableVertexAttribArray(a); }
    gl.disable(gl.BLEND);
  };
  E.under = function (x, y, w, h) { const b = new Uint8Array(4 * w * h); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(x, y, w, h, gl.RGBA, gl.UNSIGNED_BYTE, b); let s = 0; for (let i = 0; i < b.length; i += 4) s += .2126 * b[i] + .7152 * b[i + 1] + .0722 * b[i + 2]; return s / (w * h * 255); };
  return E;
}
root.Engine = Engine; root.EngineUtil = { smooth, clamp, mix };
})(window);
