'use strict';
/* One sheet, a few blocks. sheet = paper x block x block x ...
   A block is stored as v = (T/top)^(1/2.2), T = how much light its ink lets through. */
const zh = /^zh/i.test(new URLSearchParams(location.search).get('lang') || navigator.language || 'en');
document.documentElement.lang = zh ? 'zh-Hans' : 'en';
const still = matchMedia('(prefers-reduced-motion: reduce)');
const SRC = 'https://clevelandart.org/art/1984.45.1.6';
const LEAVES = [
  { id: 'citrons', en: 'Citrons', zh: '香橼' },
  { id: 'litchis', en: 'Litchis', zh: '荔枝' }
];
const INK = zh
  ? { yellow: '黄', green: '绿', pink: '粉', black: '黑', rust: '赭', line: '细墨线', caps: '红与绿', net: '壳纹' }
  : { yellow: 'yellow', green: 'green', pink: 'pink', black: 'black', rust: 'rust', line: 'fine black lines', caps: 'red and green', net: 'the skin of the fruit' };
const $ = s => document.querySelector(s), table = $('#table'), words = $('#words'), dabs = $('#dabs'), soundBtn = $('#sound');
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));

/* ---------- a spring that can be turned round at any moment ---------- */
class Spring {
  constructor(v, dur = .26, bounce = 0) { this.v = v; this.to = v; this.s = 0; this.set(dur, bounce); }
  set(dur, bounce = 0) { this.w = 2 * Math.PI / (dur * 1.25); this.z = 1 - bounce; return this; }
  step(dt) {
    if (still.matches) { this.v = this.to; this.s = 0; return false; }
    for (let n = Math.max(1, Math.ceil(dt / .004)), h = dt / n; n--;) { this.s += (-this.w * this.w * (this.v - this.to) - 2 * this.z * this.w * this.s) * h; this.v += this.s * h; }
    if (Math.abs(this.v - this.to) < 4e-4 && Math.abs(this.s) < 4e-3) { this.v = this.to; this.s = 0; return false; }
    return true;
  }
}

/* ---------- drawing ---------- */
const VS = `#version 300 es
in vec2 p; out vec2 u; void main(){ u=vec2(p.x*.5+.5,.5-p.y*.5); gl_Position=vec4(p,0.,1.); }`;
const FS = (n, green, rust) => `#version 300 es
precision highp float; in vec2 u; out vec4 o;
uniform sampler2D paper,mask; uniform sampler2D b[${n}]; uniform vec4 box[${n}]; uniform float top[${n}];
uniform float ghost[${n}],run[${n}],lift[${n}],wet[${n}];
float held(float x){ return smoothstep(0.,1.,x); }
vec3 gone=vec3(0.);
vec3 ink(sampler2D t,vec4 q,float k,float g,float r,float l,float w,bool last,bool shade,bool rust){
  vec2 c=(u-q.xy)/(q.zw-q.xy); if(c.x<0.||c.y<0.||c.x>1.||c.y>1.) return vec3(0.);
  vec3 T=pow(texture(t,c).rgb,vec3(2.2))*k;
  float front=r*1.42-.42, a=held((u.x-(1.-front-.42))/.42);         /* free edge (right) comes up first */
  float s=max(g,a)*l; vec3 gone0=gone;
  if(!last) gone+=log(max(T,vec3(.002)))*a*(1.-l);                      /* ink held away, still hidden below the black */
  vec3 x=log(max(T,vec3(.002))); float m=dot(x,vec3(.3333)), mg=dot(gone0,vec3(.3333)), h=smoothstep(.02,.2,-mg);
  float plain=smoothstep(.93,.98,gone0.g/min(mg,-1e-4));              /* 1 where the ink held away is itself black */
  if(last){ vec3 S=pow(texture(t,c,1.7).rgb,vec3(2.2))*k; float cover=smoothstep(.14,.5,-dot(log(max(S,vec3(.002))),vec3(.3333)));
    x=mix(x,vec3(min(m+mg*(1.-plain),0.)*cover),h); }                             /* where ink below is held away: black stays black ... */
  else x=mix(x,min(x,0.),h);                                       /* no ink lightens bare paper */
  if(rust){ vec3 y=log(max(T,vec3(.002)))+gone0; x=mix(x,y,h*smoothstep(.24,.46,y.r-y.b)*(1.-smoothstep(.12,.3,gone0.r-gone0.b))); }   /* rust is a body colour: it hid what lay below */
  if(shade) x=mix(x,min(m,0.)*vec3(1.088,.877,1.035),h);           /* ... and the green shade is green ink alone */
  return x*s*(1.+w*a);
}
void main(){
  vec3 c=texture(paper,u).rgb; vec3 lin=mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(.04045,c)); vec3 d=vec3(0.);
${Array.from({ length: n }, (_, i) => `  d+=ink(b[${i}],box[${i}],top[${i}],ghost[${i}],run[${i}],lift[${i}],wet[${i}],${i === n - 1},${i === green},${i === rust});`).join('\n')}
  lin=clamp(lin*exp(d),0.,1.); c=mix(lin*12.92,1.055*pow(lin,vec3(1./2.4))-.055,step(.0031308,lin));
  float m=texture(mask,u).r; o=vec4(c*m,m);
}`;
const pic = src => { const im = new Image(); im.src = src; return im.decode().then(() => im); };

function glPainter(cv, L, img) {
  const gl = cv.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: 'low-power' });
  if (!gl || gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS) < L.blocks.length + 2 || gl.getParameter(gl.MAX_TEXTURE_SIZE) < L.w) return null;
  const n = L.blocks.length, pr = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS(n, ...['green', 'rust'].map(q => L.blocks.findIndex(b => b.id === q)))]]) { const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) { console.warn(gl.getShaderInfoLog(sh)); return null; } gl.attachShader(pr, sh); }
  gl.linkProgram(pr); if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) return null; gl.useProgram(pr);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const at = gl.getAttribLocation(pr, 'p'); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  [img.paper, img.mask, ...img.blocks].forEach((im, i) => {
    gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, im); gl.generateMipmap(gl.TEXTURE_2D);
    for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.texParameterf(gl.TEXTURE_2D, gl.TEXTURE_MAX_LOD, 3);
  });
  const U = s => gl.getUniformLocation(pr, s);
  gl.uniform1i(U('paper'), 0); gl.uniform1i(U('mask'), 1); gl.uniform1iv(U('b'), L.blocks.map((_, i) => i + 2));
  gl.uniform4fv(U('box'), L.blocks.flatMap(b => [b.box[0] / L.w, b.box[1] / L.h, b.box[2] / L.w, b.box[3] / L.h])); gl.uniform1fv(U('top'), L.blocks.map(b => b.top));
  const u = ['ghost', 'run', 'lift', 'wet'].map(U);
  return st => { gl.viewport(0, 0, cv.width, cv.height); ['ghost', 'run', 'lift', 'wet'].forEach((k, i) => gl.uniform1fv(u[i], st.map(s => s[k]))); gl.drawArrays(gl.TRIANGLES, 0, 3); };
}
/* no WebGL: the same sum, worked out once for each state */
function plainPainter(cv, L, img) {
  cv.width = L.w; cv.height = L.h; const c = cv.getContext('2d'), read = im => { const t = document.createElement('canvas'); t.width = im.naturalWidth; t.height = im.naturalHeight; const x = t.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0); return x.getImageData(0, 0, t.width, t.height).data; };
  const P = read(img.paper), M = read(img.mask), B = img.blocks.map(read), lin = Float32Array.from({ length: 256 }, (_, i) => (i /= 255) <= .04045 ? i / 12.92 : ((i + .055) / 1.055) ** 2.4), g = Float32Array.from({ length: 256 }, (_, i) => (i / 255) ** 2.2); let last = '';
  return st => {
    const on = st.map(s => s.run > .5 && s.lift > .5), key = on.join(); if (key === last) return; last = key;
    const f = new Float32Array(L.w * L.h * 3), out = c.createImageData(L.w, L.h), end = L.blocks.length - 1, off = st.map((s, k) => k < end && s.run > .5 && s.lift <= .5), gone = off.some(Boolean) && on[end] ? new Float32Array(L.w * L.h).fill(1) : null; for (let i = 0, j = 0; i < P.length; i += 4) { f[j++] = lin[P[i]]; f[j++] = lin[P[i + 1]]; f[j++] = lin[P[i + 2]]; }
    const mean = (B, q, t) => Math.cbrt(Math.max(g[B[q]] * g[B[q + 1]] * g[B[q + 2]], 1e-8)) * t;
    if (gone) L.blocks.forEach((b, k) => { if (!off[k]) return; const [x0, y0, x1, y1] = b.box; for (let y = y0, q = 0; y < y1; y++) for (let x = x0; x < x1; x++, q += 4) gone[y * L.w + x] *= mean(B[k], q, b.top); });
    L.blocks.forEach((b, k) => { if (!on[k]) return; const [x0, y0, x1, y1] = b.box; let q = 0;
      if (k === end && gone) { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++, q += 4) { const i = y * L.w + x, h = clamp((-Math.log(gone[i]) - .02) / .18), m = Math.min(1, mean(B[k], q, b.top)), c = clamp((-Math.log(m) - .1) / .32), u = gone[i] ** c; for (let j = 0; j < 3; j++) { const v = g[B[k][q + j]] * b.top; f[i * 3 + j] *= (v + (m - v) * h) * u; } } return; } for (let y = y0; y < y1; y++) for (let j = (y * L.w + x0) * 3, x = x0; x < x1; x++, q++) { f[j++] *= g[B[k][q++]] * b.top; f[j++] *= g[B[k][q++]] * b.top; f[j++] *= g[B[k][q++]] * b.top; } });
    for (let i = 0, j = 0; i < out.data.length; i += 4) { for (let k = 0; k < 3; k++) { const v = clamp(f[j++]); out.data[i + k] = 255 * (v <= .0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - .055) + .5; } out.data[i + 3] = M[i]; }
    c.putImageData(out, 0, 0);
  };
}

/* ---------- a leaf ---------- */
const waiting = {}; window.leaf = L => waiting[L.name](L);
class Leaf {
  constructor(def, i) {
    this.def = def; this.i = i; this.pressed = 0; this.down = false; this.ready = false; this.live = false;
    const el = this.el = document.createElement('button'); el.type = 'button'; el.className = 'leaf'; el.hidden = true; el.innerHTML = '<span class="far"><i></i></span><span class="near"><i></i></span><canvas aria-hidden="true"></canvas>';
    this.cv = el.lastChild; this.far = el.children[0]; this.near = el.children[1]; table.append(el);
    this.x = new Spring(0, .36); this.sink = new Spring(0, .12); this.st = []; this.drag = null;
  }
  load() {
    return this.p ||= new Promise(async (ok, no) => {
      const need = fit().w * Math.min(devicePixelRatio || 1, 3), size = need > 1500 ? 'l' : 's', s = document.createElement('script');
      waiting[this.def.id] = async L => {
        const [paper, mask, ...blocks] = await Promise.all([L.paper, L.mask, ...L.blocks.map(b => b.src)].map(pic));
        for (const i of this.el.querySelectorAll('i')) i.style.maskImage = i.style.webkitMaskImage = `url(${L.shade})`;
        this.L = L; this.st = L.blocks.map(() => ({ g: new Spring(0, .12), r: new Spring(0, .28), l: new Spring(1, .2), ghost: 0, run: 0, lift: 1, wet: 0 }));
        this.paint = glPainter(this.cv, L, { paper, mask, blocks }); this.gl = !!this.paint;
        if (!this.paint) { const c = this.cv.cloneNode(); this.cv.replaceWith(c); this.cv = c; this.paint = plainPainter(c, L, { paper, mask, blocks }); }
        this.dabs = L.blocks.map((b, k) => this.dab(b, k)); this.ready = true; place(); this.label(); ok(this);
      };
      s.onerror = no; s.src = `leaf/${this.def.id}-${size}.js`; document.head.append(s);
    });
  }
  get done() { return this.ready && this.pressed >= this.st.length; }
  label() { this.el.setAttribute('aria-label', zh ? (this.done ? `${this.def.zh}，印好了` : `按一下纸，第 ${this.pressed + 1} 次，共 ${this.st.length} 次`) : (this.done ? `${this.def.en}, finished print` : `Press the paper, ${this.pressed + 1} of ${this.st.length}`)); }
  hold() { if (!this.ready || this.down) return; this.down = true; this.sink.set(.11).to = 1; if (!this.done) this.st[this.pressed].g.to = .16; sound('down'); wake(); }
  let(go) {
    if (!this.down) return; this.down = false; this.sink.set(.3, .12).to = 0;
    if (!this.done) { const s = this.st[this.pressed]; if (go) { s.r.to = 1; s.wet = still.matches ? 0 : .16; this.pressed++; sound('peel'); this.label(); hud(); if (this.done) finished(this); } else s.g.to = 0; }
    wake();
  }
  dab(b, k) {
    const e = document.createElement('button'); e.type = 'button'; e.innerHTML = `<img alt="" src="${b.dab}">`; e.setAttribute('aria-label', zh ? `按住，拿掉这块：${INK[b.id]}` : `Hold to lift this block: ${INK[b.id]}`);
    let t = 0; const off = v => { if (e.classList.contains('off') === v) return; e.classList.toggle('off', v); this.st[k].l.to = v ? 0 : 1; if (v) t = performance.now(); else if (!lifted && performance.now() - t > 400) { lifted = true; const h = words.querySelector('.h'); if (h) h.style.opacity = 0; } wake(); };
    e.addEventListener('pointerdown', ev => { if (ev.button) return; e.setPointerCapture(ev.pointerId); off(true); }); for (const t of ['pointerup', 'pointercancel', 'lostpointercapture', 'blur']) e.addEventListener(t, () => off(false));
    e.addEventListener('keydown', ev => { if (ev.key === ' ' || ev.key === 'Enter') { ev.preventDefault(); off(true); } }); e.addEventListener('keyup', () => off(false)); e.addEventListener('contextmenu', ev => ev.preventDefault());
    return e;
  }
  frame(dt) {
    let go = this.x.step(dt) | this.sink.step(dt), inkGo = false;
    for (const s of this.st) { inkGo = (s.g.step(dt) | s.r.step(dt) | s.l.step(dt)) || inkGo; if (s.wet > 0) { s.wet *= Math.exp(-dt / .55); if (s.wet < .002) s.wet = 0; inkGo = true; } s.ghost = s.g.v; s.run = clamp(s.r.v); s.lift = clamp(s.l.v); }
    const f = this.f; if (f) { const k = this.sink.v; this.el.style.transform = `translate3d(${f.x + this.x.v}px,${f.y + 2.2 * k}px,0) scale(${1 - .0022 * k})`; this.far.firstChild.style.opacity = 1 - .7 * k; this.near.firstChild.style.opacity = .7 + .3 * k; }
    if (this.ready && (inkGo || this.dirty)) { this.dirty = false; this.paint(this.st); }
    return go || inkGo;
  }
}

/* ---------- the table ---------- */
const leaves = LEAVES.map((d, i) => new Leaf(d, i)); let cur = 0;
function fit(l) {
  const W = innerWidth, H = innerHeight, r = l?.L ? l.L.h / l.L.w : .848, phone = W < 700 && H > W, short = H < 480 && !phone, side = phone ? 10 : Math.max(28, W * .035), below = phone ? 170 : short ? 16 : H < 880 ? 128 : 92, above = phone ? 40 : short ? 12 : Math.max(24, H * .035);
  const w = Math.floor(Math.min(W - (short ? 302 : 2 * side), (H - above - below) / r)), h = Math.round(w * r), x = Math.max(short ? 180 : 0, Math.round((W - w) / 2)), y = Math.round(phone ? above + (H - above - below - h) * .46 : above + (H - above - below - h) / 2); return { w, h, x, y, W, H, phone, short };
}
function place(jump = true) {
  const dpr = Math.min(devicePixelRatio || 1, 3), c = leaves[cur];
  leaves.forEach((l, i) => {
    const f = l.f = fit(l); l.el.style.width = f.w + 'px'; l.el.style.height = f.h + 'px';
    if (l.gl) { const w = Math.min(l.L.w, Math.round(Math.max(f.w * dpr, f.phone ? 1100 : 0))), h = Math.round(w * l.L.h / l.L.w); if (l.cv.width !== w || l.cv.height !== h) { l.cv.width = w; l.cv.height = h; l.dirty = true; } } else l.dirty = true;
    const open = c.done && l.ready && (c.told || i < cur), peek = f.short ? (i > cur ? 40 : 10) : f.phone ? (i > cur ? 24 : 9) : Math.min(i > cur ? 64 : 26, f.x * .42);                              /* the edge of the other leaf is the only way on */
    const to = i === cur ? 0 : i > cur ? f.W - f.x + (open ? -peek : 40) : -(f.x + f.w) + (open ? peek : -40);
    l.x.to = to; if (jump) { l.x.v = to; l.x.s = 0; }
    l.el.hidden = !l.ready; l.el.classList.toggle('aside', i !== cur); l.el.tabIndex = i === cur || open ? 0 : -1; l.el.style.zIndex = i === cur ? 1 : 2;
  });
  const f = c.f, n = c.st.length || 6, dw = n * 46 - 2, foot = $('#foot').style;
  dabs.classList.toggle('side', f.short); $('#foot').classList.toggle('side', f.short);
  soundBtn.style.right = f.short ? '48px' : '';
  if (f.short) {                                                        /* a phone on its side: words and ink go into the gutters */
    dabs.style.left = f.x + f.w + 12 + 'px'; dabs.style.top = f.y - 6 + 'px'; foot.left = Math.max(24, f.x - 250) + 'px'; foot.top = 0; foot.width = f.x - Math.max(24, f.x - 250) - 18 + 'px'; foot.height = f.H - 18 + 'px';
  } else {
    dabs.style.left = (f.phone ? f.x - 5 : f.x + f.w - dw + 6) + 'px'; dabs.style.top = f.y + f.h + 14 + 'px';
    foot.left = f.x + 'px'; foot.top = f.y + f.h + (f.phone ? (c.pressed || cur ? 70 : 20) : 22) + 'px'; foot.width = (f.phone ? f.w : f.w - dw - 24) + 'px'; foot.height = '';
  }
  const hint = $('#foot').style, low = f.H - (f.y + f.h + 82) < 46; hint.setProperty('--hx', Math.max(f.W - f.x - f.w, low ? 104 : 0) + 'px'); hint.setProperty('--hy', f.y + f.h + 58 + 'px'); words.classList.toggle('wide', !f.phone && !f.short);
  wake();
}
function hud() {
  const l = leaves[cur]; if (!l.ready) return; const want = l.dabs.slice(0, l.pressed);
  [...dabs.children].forEach(e => { if (!want.includes(e)) e.remove(); }); want.forEach(e => { if (!e.isConnected) { dabs.append(e); if (!still.matches) e.animate([{ transform: 'scale(.6)', opacity: 0 }, { transform: 'none', opacity: 1 }], { duration: 240, easing: 'cubic-bezier(.2,.9,.3,1)' }); } });
  const link = t => `<a href="${SRC}" target="_blank" rel="noopener">${t}</a>`;
  const first = cur === 0, name = zh ? `${link(l.def.zh)}　《十竹斋书画谱·果谱》初版　胡正言编印，金陵，1633 年` : `${link(l.def.en)}, from the Ten Bamboo Studio woodblock album, first edition. Hu Zhengyan, Nanjing, 1633.`;
  const ours = zh ? (first ? '怎么分版、先印哪块，是我们猜的，当年多半不止这几块。颜色底下的纸是补的。原作藏克利夫兰艺术博物馆。' : '这一张的版，也是我们猜的。原作藏克利夫兰艺术博物馆。') : (first ? 'The blocks and their order are our guess; there were probably more. The paper under the colour is filled in. Original: Cleveland Museum of Art.' : 'Here too the blocks are our guess. Original: Cleveland Museum of Art.');
  const hint = first && !lifted ? `<p class="h">${zh ? '按住一种颜色，把它揭掉。' : 'Hold a colour to lift it off.'}</p>` : '';
  const say = l.done ? `<p>${name}</p><p class="q">${ours}</p>${hint}` : cur || l.pressed > 1 ? '' : `<p>${l.pressed ? (zh ? '再按一下。' : 'Again.') : zh ? '按一下纸。' : 'Press the paper.'}</p>`;
  place(false);
  if (words.dataset.s !== say) { words.dataset.s = say; words.innerHTML = say; if (say && !still.matches) words.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 240 }); }
}
function finished(l) {
  const o = leaves[cur + 1]; if (!o) return place(false);
  o.load().then(() => setTimeout(() => { if (leaves[cur] !== l) return; const seen = l.told; l.told = true; place(); if (still.matches || seen) return; const to = o.x.to; o.x.v = o.f.W - o.f.x + 40; o.x.s = 0; o.x.set(.42).to = to - (o.f.phone ? 34 : 46); wake(); setTimeout(() => { if (leaves[cur] === l) { o.x.set(.36).to = to; wake(); } }, 420); }, still.matches ? 0 : l.f.phone ? 1500 : 800));
}
function turn(i) { leaves[cur].told = true; cur = i; [...dabs.children].forEach(e => e.remove()); sound('turn'); place(false); hud(); leaves[i].label(); }

let raf = 0, t0 = 0, lifted = false;
function wake() { if (!raf) { t0 = 0; raf = requestAnimationFrame(tick); } }
function tick(t) { const dt = t0 ? Math.min(.05, (t - t0) / 1000) : 1 / 60; t0 = t; let go = false; for (const l of leaves) go = l.frame(dt) || go; raf = go ? requestAnimationFrame(tick) : 0; }

for (const l of leaves) {
  const e = l.el; let id = null;
  e.addEventListener('pointerdown', v => { if (v.button || id !== null) return; if (l.i !== cur) return; id = v.pointerId; e.setPointerCapture(id); l.hold(); });
  const up = go => v => { if (v.pointerId !== id) return; id = null; const r = e.getBoundingClientRect(), m = 30; l.let(go && v.clientX > r.left - m && v.clientX < r.right + m && v.clientY > r.top - m && v.clientY < r.bottom + m); };
  e.addEventListener('pointerup', up(true)); e.addEventListener('pointercancel', up(false));
  e.addEventListener('click', v => { if (l.i !== cur && leaves[cur].done) turn(l.i); });
  e.addEventListener('keydown', v => { if (v.key !== ' ' && v.key !== 'Enter') return; if (l.i !== cur) return; v.preventDefault(); if (!v.repeat) l.hold(); });
  e.addEventListener('keyup', v => { if ((v.key === ' ' || v.key === 'Enter') && l.i === cur) { v.preventDefault(); l.let(true); } });
  e.addEventListener('blur', () => l.let(false)); e.addEventListener('contextmenu', v => v.preventDefault());
}
addEventListener('keydown', v => { if (!leaves[cur].done || v.target.closest('#dabs')) return; if (v.key === 'ArrowRight' && leaves[cur + 1]?.ready) turn(cur + 1); if (v.key === 'ArrowLeft' && cur) turn(cur - 1); });
addEventListener('resize', () => place());

/* ---------- sound: made here, not recorded; nobody left a description of the real one ---------- */
let ac = null, noise = null, on = false;
const say = () => { soundBtn.textContent = on ? (zh ? '声音：开，是想象的' : 'Sound: on, imagined') : (zh ? '声音：关' : 'Sound: off'); soundBtn.setAttribute('aria-pressed', on); }; say();
soundBtn.addEventListener('click', () => { on = !on; say(); if (on && !ac) { ac = new (window.AudioContext || window.webkitAudioContext)(); noise = ac.createBuffer(1, ac.sampleRate * 2, ac.sampleRate); const d = noise.getChannelData(0); let b = 0; for (let i = 0; i < d.length; i++) { const w = Math.random() * 2 - 1; b = .97 * b + .03 * w; d[i] = w * .35 + b * 3; } } ac?.resume(); });
function hiss(at, len, f0, f1, q, vol, rough = 0) {
  const s = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain(), t = ac.currentTime + at; s.buffer = noise; f.type = 'bandpass'; f.Q.value = q; f.frequency.setValueAtTime(f0, t); f.frequency.exponentialRampToValueAtTime(f1, t + len);
  const n = 40, c = new Float32Array(n); for (let i = 0; i < n; i++) { const x = i / (n - 1); c[i] = vol * Math.sin(Math.PI * x ** .7) ** 1.3 * (1 - rough * Math.random()); } g.gain.setValueCurveAtTime(c, t, len); s.connect(f).connect(g).connect(ac.destination); s.start(t, Math.random()); s.stop(t + len + .02);
}
function sound(k) {
  if (!on || !ac) return;
  if (k === 'down') { hiss(0, .07, 240, 130, .8, .5); hiss(.01, .1, 2400, 1500, .6, .05, .3); }
  if (k === 'peel') { hiss(0, .15, 1100, 1700, .7, .07, .35); hiss(.09, .24, 2600, 5200, .9, .06, .6); }
  if (k === 'turn') hiss(0, .34, 1400, 3200, .6, .06, .4);
}

leaves[0].load().then(l => { l.sink.v = 0; place(); hud(); l.el.animate?.([{ opacity: 0 }, { opacity: 1 }], { duration: still.matches ? 0 : 240 }); }, () => { words.textContent = zh ? '图没有读到。请把整个文件夹放在一起再打开。' : 'The picture did not load. Keep the whole folder together and open it again.'; });
