// The page: 72 leaves side by side in a native scroller, the ring of the year, day and night, and the picture to keep.
'use strict';
{
const D = window.DATA, P = D.p, $ = s => document.querySelector(s), year = $('#year'), ring = $('#ring'), wheel = $('#wheel');
let L = new URLSearchParams(location.search).get('lang'); try { L = L || localStorage.getItem('bay72-lang') || localStorage.getItem('ink-lang'); } catch {}
if (L !== 'zh' && L !== 'en') L = /^zh/i.test(navigator.language) ? 'zh' : 'en';
const T = (zh, en) => L === 'zh' ? zh : en, nameOf = i => T(P[i].name, P[i].name_en), NUM = '一二三', MON = 'January February March April May June July August September October November December'.split(' ');
const HOME = 'https://terryli710.github.io/', still = matchMedia('(prefers-reduced-motion:reduce)'), esc = s => String(s).replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`), mod = i => (i % 72 + 72) % 72;

// ---------- days: everything is counted in Pacific time, whole days since 1970 ----------
const DAY = 864e5, dayOf = iso => Date.parse(iso + 'T00:00Z') / DAY;
const pacific = t => new Intl.DateTimeFormat('en-CA', { timeZone: 'America/Los_Angeles', year: 'numeric', month: '2-digit', day: '2-digit' }).format(t);
function startOf(y, i) { let d = dayOf(D.first[y]); for (let k = 0; k < i; k++) d += +D.len[y][k]; return d; }
function find(iso) {                                        // the day's year of periods and its place in it
  const d = dayOf(iso); let y = +iso.slice(0, 4); if (d < dayOf(D.first[y])) y--;
  let i = 0, s = dayOf(D.first[y]); while (d >= s + +D.len[y][i]) s += +D.len[y][i++];
  return { y, i };
}
let today = find(pacific(Date.now()));
// The leaves run from half a year back to half a year ahead of today, so today has its past on the left and its future on the right.
const order = Array.from({ length: 72 }, (_, k) => mod(today.i - 36 + k)), place = []; order.forEach((i, k) => place[i] = k);
function span(i) {
  const k = place[i] - 36, y = today.y + Math.floor((today.i + k) / 72), a = new Date(startOf(y, i) * DAY), b = new Date((startOf(y, i) + +D.len[y][i] - 1) * DAY);
  const [m, n, d, e] = [a.getUTCMonth(), b.getUTCMonth(), a.getUTCDate(), b.getUTCDate()];
  return T(`${m + 1} 月 ${d} ${m === n ? '' : `日 - ${n + 1} 月 `}${m === n ? '- ' : ''}${e} 日`, `${MON[m]} ${d} - ${m === n ? '' : MON[n] + ' '}${e}`);
}
const count = i => T(`${P[i].term} ${NUM[i % 3]}候`, P[i].term_en), day = i => T(`${count(i)} · <span class="span">${span(i)}</span>`, `<span class="span">${span(i)}</span> · ${count(i)}`);

// ---------- colour: the ground is given, the ink is chosen by contrast ----------
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), hex = c => '#' + c.map(v => Math.round(v).toString(16).padStart(2, '0')).join('');
const lum = h => { const [r, g, b] = rgb(h).map(v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4); return .2126 * r + .7152 * g + .0722 * b; };
const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + .05) / (y + .05); };
const mix = (a, b, t) => hex(rgb(a).map((v, i) => v + (rgb(b)[i] - v) * t));
function look(i, night) {
  const [, day, dark, accent] = P[i].g, g = night ? dark : day, deep = ratio(g, '#1f2326') > ratio(g, '#f6f2e8');
  let ink = night ? '#dcd7c9' : deep ? '#1f2326' : '#f6f2e8'; if (ratio(ink, g) < 7) ink = deep ? '#0d0f11' : '#fffefa';     // middle grounds need the strongest ink
  let t = .34; while (t > 0 && ratio(mix(ink, g, t), g) < 4.8) t -= .02;
  let acc = accent, k = 0; while (ratio(acc, g) < 3 && k < 1) acc = mix(accent, ink, k += .05);
  return { g, ink, mut: mix(ink, g, Math.max(0, t)), old: mix(ink, g, Math.max(0, Math.min(t, .14))), acc };
}
const paint = (el, c) => { for (const k in c) el.style.setProperty('--' + k, c[k]); };

// ---------- the leaves ----------
const angle = i => Math.PI + (i - 63) * Math.PI / 36;
const at = (r, a, x = 0, y = 0) => [x + r * Math.sin(a), y - r * Math.cos(a)].map(v => v.toFixed(1));
function arc(i) {                                           // a short piece of the ring, close set: a quarter of a year to either side, this one in the middle
  let s = '';
  for (let k = -18; k <= 18; k++) {
    const j = mod(i + k), a = k * .0295, len = 3.5 + 17 * P[i].curve[j] / 100 + (k ? 0 : 3), [x, y] = at(200, a, 120, 226), [u, v] = at(200 + len, a, 120, 226), [m, n] = at(194.5, a, 120, 226);
    s += `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}"${k ? ` opacity="${Math.min(1, (20.5 - Math.abs(k)) / 9).toFixed(2)}"` : ' class="on"'}/>${j === today.i ? `<circle class="today" cx="${m}" cy="${n}" r="2.1"/>` : ''}`;
  }
  const way = (to, d, name) => `<button type="button" data-go="${to}" aria-label="${name}"><svg viewBox="0 0 12 20" aria-hidden="true"><path d="${d}"/></svg></button>`;
  return `<div class="dial">${way(mod(i - 1), 'M8.5 4 3.5 10l5 6', T('前一候', 'Five days back'))}<button class="open" type="button" data-do="ring" tabindex="-1" aria-hidden="true"><svg class="arc" viewBox="0 0 240 58">${s}</svg></button>${way(mod(i + 1), 'M3.5 4l5 6-5 6', T('后一候', 'Five days on'))}</div>`;
}
const big = n => n.toLocaleString('en-US');
const mon = (p, en) => en ? p.links.months.map(m => new Date(2026, m - 1, 9).toLocaleString('en-US', { month: 'long' })).join(' and ') : `${p.links.months.join('、')} 月`;
const to = (u, t) => `<a href="${esc(u)}" target="_blank" rel="noopener">${t}</a>`;

// ---------- the map: one ground for all leaves, a dot for every 200 m where somebody met it ----------
const M = window.MAP, SIX = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_', six = Object.fromEntries([...SIX].map((c, i) => [c, i]));
const TOWN = [['San Francisco', 58, 133, 'middle', '旧金山'], ['Oakland', 152, 112, 'start', '奥克兰'], ['Palo Alto', 182, 296, 'end', 'Palo Alto'], ['San José', 284, 352, 'middle', '圣何塞']];
const dots = s => { let d = ''; for (let k = 0; k < s.length; k += 3) { const c = six[s[k]] << 12 | six[s[k + 1]] << 6 | six[s[k + 2]]; d += `M${c % M.w + .5} ${(c / M.w | 0) + .5}h0`; } return d; };
document.body.insertAdjacentHTML('beforeend', `<svg width="0" height="0" style="position:absolute" aria-hidden="true"><symbol id="bay" viewBox="0 0 ${M.w} ${M.h}"><path class="land" d="${M.land}"/><path class="park" d="${M.park}"/></symbol></svg>`);
function map(i) {
  const m = M.p[i];
  return `<svg class="map" viewBox="0 0 ${M.w} ${M.h}" aria-hidden="true"><use href="#bay"/><path class="far" d="${dots(m.far)}"/><path class="near" d="${dots(m.near)}"/>${TOWN.filter(([, x, y, a]) => !m.top.some(([, , u, v]) => Math.abs(v - y + 3) < 14 && Math.abs(u - x - (a === 'start' ? 18 : a === 'end' ? -20 : 0)) < 38)).map(([t, x, y, a, z]) => `<text class="town" x="${x}" y="${y}" text-anchor="${a}">${T(z, t)}</text>`).join('')}${m.top.map(([, , x, y], k) => `<g class="top"><circle cx="${x}" cy="${y}" r="8.5"/><text x="${x}" y="${y}">${k + 1}</text></g>`).join('')}</svg>`;
}
const share = '<svg viewBox="0 0 18 20" aria-hidden="true"><path d="M9 12.5V2M5.2 5.4 9 1.8l3.8 3.6M5.5 8.5H2.8v9.7h12.4V8.5h-2.7"/></svg>', nb = s => `<span style="white-space:nowrap">${s}</span>`;
const BOOK = { 月令七十二候集解: 'Collected Explanations of the Seventy-Two Periods, credited to Wu Cheng (1249-1333)', 七修類稿: 'Classified Notes in Seven Parts, by Lang Ying (1487-1566)' };
const low = s => s[0].toLowerCase() + s.slice(1);
function leaf(i) {                                          // one language at a time; the other one is a button away
  const p = P[i], B = p.klass === 'B', zh = L === 'zh', k = zh ? 0 : 1, mind = p.mind && p.mind[k], why = p.why ? p.why[k] : '', two = p.links.months.length > 1, name = nameOf(i), about = to(p.links.about, `<span lang="en">${esc(p.links.title)}</span>`);
  return `<article id="hou-${i}" data-i="${i}" tabindex="-1" aria-label="${esc(name)}"><div class="leaf">
<div class="pic"><img alt="" draggable="false"></div>
<nav class="top"><button type="button" data-do="about">${T('这是什么', 'What is this?')}</button><button type="button" data-do="lang" lang="${zh ? 'en' : 'zh-Hans'}">${zh ? 'English' : '中文'}</button></nav>
${zh ? `<header class="names" lang="zh-Hant-TW"><h2>${p.name}</h2><p>${p.old}</p></header>` : ''}
<div class="say"><p class="day">${day(i)}<button type="button" data-do="save" aria-label="${T('存图，分享', 'Save or share the picture')}" title="${T('存图，分享', 'Save or share')}">${share}</button></p>
${zh ? '' : `<header class="title"><h2>${esc(name)}</h2><p>In old China: ${esc(low(p.old_en))}</p></header>`}<p class="line">${zh ? p.zh : esc(p.en)}</p>
<p class="small">${zh ? p.at : esc(p.at_en)}</p>${mind ? `
<p class="mind">${esc(mind)}</p>` : ''}
${arc(i)}
<p class="turn"><button type="button" data-do="ring">${T('一年', 'The year')}</button><button type="button" data-do="today"${i === today.i ? ' hidden' : ''}>${T('今天', 'Today')}</button></p>
<button class="down" type="button" data-do="more">${T('更多', 'More')}<svg viewBox="0 0 16 9" aria-hidden="true"><path d="M2 2l6 5 6-5"/></svg></button></div></div>
<div class="more">${zh ? `<div class="book" lang="zh-Hant-TW"><b>${p.old}</b><span>${p.line}。</span><small>${p.src}</small></div>
<p>${p.plain}</p>` : `<div class="gloss"><p class="small">The old sign for these five days</p><h3>${esc(p.old_en)}</h3><p>${esc(p.plain_en)}</p><p class="small">In Chinese <span lang="zh-Hant-TW">${p.old}</span>. ${esc(p.term_en)}, ${['first', 'second', 'third'][i % 3]} of three. From <cite>${BOOK[p.src]}</cite>.</p></div>`}
<section class="where"><p class="kind">${T('在哪里能碰上', 'Where to meet it')}</p><div class="hold"></div>
<ol>${M.p[i].top.map(([t, n], k) => `<li><b>${k + 1}</b><span lang="en">${esc(t)}</span><i>${big(n)}${T(' 次', ' times')}</i></li>`).join('')}</ol>
<p class="small">${zh ? `每个点，都有人在 ${mon(p, 0)}拍到过它。<span class="one"><span class="key near"></span>正是这五天</span>，<span class="one"><span class="key far"></span>${two ? '这两个月' : '这个月'}里别的日子</span>。数字是大家拍到它最多的地方。${to(p.links.map, '在 iNaturalist 上看他们拍的照片')}`
  : `At every dot somebody photographed it in ${mon(p, 1)}: <span class="one"><span class="key near"></span>in these five days</span>, <span class="one"><span class="key far"></span>on other days of ${two ? 'those months' : 'the month'}</span>. The numbers mark where it was photographed most. ${to(p.links.map, 'Their photographs, on iNaturalist')}`}</p></section>
<section><p class="kind">${zh ? p.sp : esc(p.sp_en)} <i lang="la">${p.latin}</i></p>
<p>${zh ? `为什么是它？2016 到 2025 年，每到这五天，湾区一共有 ${big(p.people)} 个人拍到过它，记下 ${big(p.n)} 次${p.less ? '，城市自然挑战赛那几天没算进来' : ''}。在大家这五天拍到的所有东西里，它占的比例是全年平均的 ${p.lift} 倍${B ? '' : '，跟前后各五天放在一起平均，一年里就数这时候最高'}。按这个规则给这五天的动植物排名，它排第 ${p.rank}，再从靠前的里面挑一种走得到、看得见的，就是它了。${why}${p.intro ? '它是外来的，不是本地原有。' : ''}`
  : `Why this one? In these five days, from 2016 to 2025, ${big(p.people)} people photographed it around the Bay, ${big(p.n)} times in all${p.less ? ', not counting the days of the City Nature Challenge' : ''}. Its share of everything people saw then is ${p.lift} times its average for the year${B ? '' : ', and when you average that with the five days on either side, this is the highest point of its year'}. A rule ranks the plants and animals of these five days, and it came in at number ${p.rank}; from the top few we picked one you can walk to and see. ${esc(why)}${p.intro ? ' It was brought here and is not native.' : ''}`}</p></section>
<section class="mind">${p.bane ? `<p>${zh ? `疑心吃了有毒的东西，别等发作，马上就医，或打加州毒物控制中心 ${nb('1-800-222-1222')}，全天有人。狗误食，马上找兽医，或打美国防止虐待动物协会的动物毒物热线 ${nb('888-426-4435')}，全天有人，可能收费。`
  : `If anyone may have eaten something poisonous, do not wait for symptoms: get medical care, or call California Poison Control, ${nb('1-800-222-1222')}, day and night. For a dog, call a vet at once, or ASPCA Poison Control, ${nb('888-426-4435')}, day and night; a fee may apply.`}</p>` : ''}<p>${zh ? '走山路时别离开小路，别进高草，那里有蜱虫，天暖时还有响尾蛇。林边多毒橡树，叶子三片一组，冬天只剩光枝，也有毒，别碰。回家查一查蜱虫。'
  : 'On the trails, keep to the path and out of tall grass: there are ticks, and in the warm months rattlesnakes. Poison oak has leaves in threes, in winter only bare stems, harmful too; do not touch it. Check for ticks when you get home.'}</p></section>
<section class="small"><p>${zh ? `${p.links.like ? '跟它很像的那种致命蘑菇' : '关于它'}：${about}，` : `${p.links.like ? 'The deadly mushroom that looks like it' : 'More about it'}: ${about}, `}<span lang="en">${esc(p.links.source)}</span></p>
${zh ? `<p>${p.g[0] ? `底色：${p.g[0]}。` : ''}记录来自 iNaturalist，经 GBIF 取得，共 ${big(D.total)} 条，每年春天城市自然挑战赛那几天不算在内。这里说的比例，只是大家拍到它的多少，不代表它实际有多少。地图上没画位置太粗的，和 iNaturalist 为保护它而藏起位置的。公园边界来自加州保护地数据库，海岸线来自美国人口普查局。</p>`
  : `<p>Records from iNaturalist through GBIF, ${big(D.total)} in all, the days of the City Nature Challenge each spring left out. A share tells you how often people photographed it, not how many of them are out there. The map leaves out rough positions, and those iNaturalist hides to protect a species.</p>`}
<p lang="en">iNaturalist contributors, iNaturalist (2026). iNaturalist Research-grade Observations. iNaturalist.org. Occurrence dataset https://doi.org/10.15468/ab3s5x accessed via GBIF.org on 2026-12-29. California Protected Areas Database (CPAD 2026a), GreenInfo Network. US Census Bureau.</p></section></div></article>`;
}

// ---------- what is this: the calendar for somebody who never heard of it ----------
function about() {
  const A = D.about[L], par = k => `<section><h3>${esc(A[k][0])}</h3>${A[k].slice(1).map(t => `<p>${esc(t)}</p>`).join('')}`;
  let s = ''; const bend = (r, a, b) => { const [x, y] = at(r, a, 200, 200), [u, v] = at(r, b, 200, 200); return `M${x} ${y}A${r} ${r} 0 0 1 ${u} ${v}`; };
  for (let j = 0; j < 72; j++) { const [x, y] = at(134, angle(j), 200, 200), [u, v] = at(j === today.i ? 156 : 147, angle(j), 200, 200); s += `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}"${j === today.i ? ' class="on"' : ''}/>`; }
  for (let j = 0; j < 24; j++) s += `<path class="term${j === Math.floor(today.i / 3) ? ' on' : ''}" d="${bend(122, angle(j * 3 - .3), angle(j * 3 + 2.3))}"/>`;
  [[63, T('冬至', 'winter solstice'), 0], [9, T('春分', 'spring|equinox'), 1], [27, T('夏至', 'summer solstice'), 0], [45, T('秋分', 'autumn|equinox'), 1]].forEach(([j, t, side]) => { const [x, y] = at(side ? 106 : 100, angle(j + 1), 200, 200); s += `<text x="${x}" y="${y}"${side ? ` style="text-anchor:${j < 27 ? 'start' : 'end'}"` : ''}>${t.split('|').map((w, n, all) => `<tspan x="${x}" y="${+y + (n - (all.length - 1) / 2) * 16}">${w}</tspan>`).join('')}</text>`; });
  $('#about').innerHTML = `<div class="sheet"><button type="button" class="shut" aria-label="${T('关上', 'Close')}"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3l10 10M13 3 3 13"/></svg></button><h2>${T('这是什么', 'What is this?')}</h2><p class="lead">${esc(A.lead)}</p>
${par('how')}<figure><svg viewBox="40 40 320 320" aria-hidden="true">${s}<text x="200" y="192">${T('外圈 72 候', '72 periods outside')}</text><text x="200" y="210">${T('内圈 24 节气', '24 terms inside')}</text></svg><figcaption class="small">${T('长的那一根是今天：', 'The long line is today: ')}${day(today.i)}</figcaption></figure></section>
${par('from')}</section>${par('odd')}</section>${par('deer')}</section>${par('again')}<ul>${A.rows.map(([a, b]) => `<li><span>${a}</span>${esc(b)}</li>`).join('')}</ul></section>${par('ours')}</section>
<section class="small"><p>${T('出处：', 'Sources: ')}${A.src.map(([u, t]) => to(u, esc(t))).join(T('，', ', '))}${T('。', '. ')}${A.src_note}</p><p>${T(`这一页是${to(HOME, '李易恒')}做的，2026 年。文字和画用了 AI 帮忙，还没有请专家看过。`, `Made by ${to(HOME, 'Yiheng Li')}, 2026. AI helped with the words and the pictures, and no expert has checked them yet.`)}</p></section>
<p class="words"><button type="button" class="back">${T('看今天这一候', 'See these five days')}</button></p></div>`;
}
const leaves = [];
function write() {                                          // the whole page in the language chosen
  document.documentElement.lang = T('zh-Hans', 'en'); document.title = T('湾区七十二候', 'Seventy-two seasons of the Bay Area');
  year.innerHTML = order.map(leaf).join(''); for (const el of year.children) leaves[el.dataset.i] = el;
  for (const el of document.querySelectorAll('[data-zh]')) el.textContent = el.dataset[L];
  for (const el of document.querySelectorAll('[data-label]')) el.setAttribute('aria-label', el.dataset.label.split('|')[L === 'zh' ? 0 : 1]);
  about();
}
write();

// ---------- day and night ----------
let pick = 'auto', night = false; try { pick = localStorage.getItem('bay72-look') || localStorage.getItem('ink-mode') || 'auto'; } catch {}
const dark = matchMedia('(prefers-color-scheme:dark)');
function light() {
  const t = document.documentElement.dataset.theme, was = night;
  night = pick === 'night' || pick === 'auto' && (t ? t === 'dark' : dark.matches);
  leaves.forEach((el, i) => paint(el, look(i, night)));
  document.documentElement.style.colorScheme = night ? 'dark' : 'light';
  for (const b of ring.querySelectorAll('[data-look]')) b.setAttribute('aria-pressed', b.dataset.look === pick);
  if (was !== night) for (const im of year.querySelectorAll('img[src]')) im.removeAttribute('src');
  settle(cur);
}
dark.addEventListener('change', light); new MutationObserver(light).observe(document.documentElement, { attributeFilter: ['data-theme'] });

// ---------- moving about ----------
let cur = today.i;
const file = i => `img/${String(i).padStart(2, '0')}-${night ? 'night' : 'day'}.webp`;
function settle(i) {
  cur = i; const hold = leaves[i].querySelector('.hold'); if (!hold.firstChild) hold.innerHTML = map(i); paint(document.body, look(i, night)); leaves.forEach((el, j) => el.inert = j !== i);
  for (const k of [0, 1, -1, 2, -2]) { const el = leaves[order[place[i] + k]], im = el && el.querySelector('img'); if (im && !im.getAttribute('src')) { im.classList.remove('in'); im.onload = () => im.classList.add('in'); im.src = file(+el.dataset.i); } }
}
function go(i, soft) {
  i = mod(i); const near = Math.abs(place[i] - place[cur]) === 1;
  leaves[i].scrollTop = 0; if (!near) settle(i);
  year.scrollTo({ left: place[i] * year.clientWidth, behavior: soft && near && !still.matches ? 'smooth' : 'instant' });
}
year.addEventListener('scroll', () => { const i = order[Math.round(year.scrollLeft / year.clientWidth)]; if (i !== undefined && i !== cur) { leaves[i].scrollTop = 0; settle(i); } }, { passive: true });
let wide = innerWidth; addEventListener('resize', () => { if (innerWidth !== wide) { wide = innerWidth; const i = cur; year.scrollTo({ left: place[i] * year.clientWidth, behavior: 'instant' }); } });
const down = (el, y) => el.scrollBy({ top: y, behavior: still.matches ? 'instant' : 'smooth' });
year.addEventListener('click', e => {
  const b = e.target.closest('[data-do],[data-go]'); if (!b) return;
  if (b.dataset.go) return go(+b.dataset.go, 1);
  ({ more: () => down(leaves[cur], leaves[cur].clientHeight * .86), ring: show, about: () => { about(); paint($('#about'), look(cur, night)); $('#about').showModal(); $('#about').focus({ focusVisible: false }); $('#about').scrollTop = 0; }, lang: () => { L = T('en', 'zh'); try { localStorage.setItem('bay72-lang', L); } catch {} const i = cur; write(); light(); go(i); }, today: () => go(today.i, 1), save })[b.dataset.do]();
});
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || $('#shot').open || $('#about').open) return;
  const side = { ArrowLeft: -1, ArrowRight: 1 }[e.key], el = leaves[cur];
  if (ring.open) { if (side) turn(sel + side); else if (e.key === 'Home') turn(today.i); else if (e.key === 'Enter' && e.target === wheel) ring.close(); else return; }
  else if (side) go(cur + side, 1); else if (e.key === 'Home') go(today.i, 1);
  else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') down(el, e.key === 'ArrowDown' ? 90 : -90);
  else if (e.key === 'PageDown' || e.key === 'PageUp' || e.key === ' ' && e.target.tagName !== 'BUTTON') down(el, el.clientHeight * (e.key === 'PageUp' || e.shiftKey ? -.86 : .86));
  else return;
  e.preventDefault();
});

$('#about').addEventListener('click', e => { if (e.target.closest('.shut')) $('#about').close(); else if (e.target.closest('.back')) { $('#about').close(); go(today.i); } });

// ---------- the ring: winter solstice at the foot, spring on the left, summer on top ----------
let sel = cur;
const even = (f, max, step) => { const n = f(max).length; while (max > 3 * step && f(max - step).length === n) max -= step; return f(max); };      // the narrowest that keeps the number of lines
function rows(t, max) { const o = ['']; for (const w of t.split(/ |(?<=-to-)/)) (o[o.length - 1] && o[o.length - 1] + ' ' + w).length > max ? o.push(w) : o[o.length - 1] += (o[o.length - 1] && ' ') + w; return o; }
function draw() {
  const c = P[sel].curve, n = nameOf(sel), H = L === 'zh' ? ' lang="zh-Hant-TW"' : ''; let s = '';
  for (let j = 0; j < 72; j++) { const a = angle(j), [x, y] = at(118, a, 200, 200), [u, v] = at(123 + 42 * c[j] / 100, a, 200, 200); s += `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}"${j === sel ? ' class="on"' : ''}/>`; }
  const [tx, ty] = at(109, angle(today.i), 200, 200); s += `<circle class="today" cx="${tx}" cy="${ty}" r="3"/>`;
  [[T('冬', 'winter'), 200, 295], [T('春', 'spring'), T(105, 112), 200], [T('夏', 'summer'), 200, 105], [T('秋', 'autumn'), 295, 200]].forEach(([t, x, y]) => s += `<text x="${x}" y="${y}"${H}>${t}</text>`);
  const N = L === 'zh' ? [...n] : even(m => rows(n, m), 13, 1); N.forEach((t, k) => s += `<text class="name${T('', ' en')}" x="200" y="${200 + (k - (N.length - 1) / 2) * T(38, 24)}"${H}>${esc(t)}</text>`);
  wheel.innerHTML = s; wheel.setAttribute('aria-valuenow', sel + 1); wheel.setAttribute('aria-valuetext', `${n}, ${count(sel)}, ${span(sel)}`);
  $('#when').innerHTML = day(sel); paint(ring, look(sel, night)); $('#now').hidden = sel === today.i;
}
function turn(i) { sel = mod(i); draw(); }
function show() {                                           // the short piece grows into the whole ring: same lines, same centre, then it turns to where the season sits
  const a = leaves[cur].querySelector('.arc').getBoundingClientRect(); sel = cur; draw(); ring.showModal(); wheel.focus({ focusVisible: false });
  if (still.matches || a.top > innerHeight || a.bottom < 0) return;
  const w = wheel.getBoundingClientRect(), k = a.width / 240, turn = ((angle(sel) + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI, t = { duration: 380, easing: 'cubic-bezier(.22,.9,.3,1)' };
  wheel.animate([{ transform: `translate(${a.left + 120 * k - w.left - w.width / 2}px,${a.top + 226 * k - w.top - w.height / 2}px) scale(${200 * k / (118 * w.width / 344)}) rotate(${-turn}rad)` }, { transform: 'none' }], t);
  for (const el of [...wheel.querySelectorAll('text'), $('#when'), $('#how'), ...ring.querySelectorAll('.words')]) el.animate([{ opacity: 0 }, { opacity: 0, offset: .45 }, { opacity: 1 }], t.duration);
}
ring.addEventListener('close', () => { if (sel !== cur) go(sel); });
let from = null;
const aim = e => { const b = wheel.getBoundingClientRect(), x = e.clientX - b.left - b.width / 2, y = e.clientY - b.top - b.height / 2, r = Math.hypot(x, y) / b.width * 344; return { r, i: mod(Math.round((Math.atan2(x, -y) - Math.PI) / Math.PI * 36) + 63) }; };
wheel.onpointerdown = e => { const p = aim(e); from = p.r < 84 ? 'name' : 'band'; if (from === 'band') { wheel.setPointerCapture(e.pointerId); turn(p.i); } };
wheel.onpointermove = e => { if (from !== 'band') return; const p = aim(e); if (p.r > 30 && p.i !== sel) turn(p.i); };
wheel.onpointerup = e => { if (from === 'name' && aim(e).r < 84) ring.close(); from = null; }; wheel.onpointercancel = () => from = null;
$('#open').onclick = () => ring.close(); $('#now').onclick = () => { turn(today.i); wheel.focus({ focusVisible: false }); };
for (const b of ring.querySelectorAll('[data-look]')) b.onclick = () => { pick = b.dataset.look; try { localStorage.setItem('bay72-look', pick); } catch {} light(); draw(); };

// ---------- the picture to keep: 1080 x 1680, or a little taller ----------
let hush; const say = t => { const n = $('#note'); n.textContent = t; n.classList.add('in'); clearTimeout(hush); hush = setTimeout(() => n.classList.remove('in'), 2600); };
function wrap(c, text, max, han) {                          // lines that fit; no line begins with a stop
  const parts = han ? text.match(/[A-Za-z0-9'. -]+|./gu) : text.split(/(?<= )/), out = ['']; 
  for (const w of parts) { const l = out[out.length - 1]; if (c.measureText(l + w.trimEnd()).width > max && !'，。、；：？！」'.includes(w)) out.push(w); else out[out.length - 1] += w; }
  return out;
}
async function picture(i) {
  const p = P[i], { g, ink, mut, old } = look(i, night), W = 1080, cv = document.createElement('canvas'), c = cv.getContext('2d'); cv.width = W;
  const im = new Image(); im.src = file(i); await im.decode();
  const zh = L === 'zh', k = zh ? 0 : 1, title = '78px Title', it = 'italic 36px Latin';
  await Promise.all([['112px Names', p.name], ['42px Old', p.old], ['38px Han', p.zh], ['32px Latin', p.en], [title, p.name_en], [it, p.old_en]].map(([f, t]) => document.fonts.load(f, t)));
  let y = 1430; const O = [], lines = (f, k, step, l) => { for (const t of l) { O.push([f, k, t, y]); y += step; } }, set = (f, k, step, t) => { c.font = f; for (const l of wrap(c, t, W - 152, zh)) { O.push([f, k, l, y]); y += step; } y += 8; };
  if (!zh) { c.font = title; lines(title, ink, 82, even(m => wrap(c, p.name_en, m), W - 152, 20)); y += 6; c.font = it; lines(it, mut, 46, wrap(c, `In old China: ${low(p.old_en)}`, W - 152)); y += 22; }
  set('40px Latin, Han', ink, zh ? 62 : 54, zh ? p.zh : p.en); if (p.mind) set('32px Latin, Han', ink, zh ? 46 : 43, p.mind[k]);
  const H = cv.height = Math.max(1680, y + 28);           // a little taller when the leaf has a warning
  c.fillStyle = g; c.fillRect(0, 0, W, H); c.drawImage(im, 0, 0, W, 1350); c.textBaseline = 'top';
  const col = (t, f, size, step, x, y, k) => { c.font = `${size}px ${f}`; c.fillStyle = k; c.textAlign = 'center'; [...t].forEach((h, n) => c.fillText(h, x, y + n * step)); };
  if (zh) { col(p.name, 'Names', 128, 144, W - 76 - 64, 124, ink); col(p.old, 'Old', 50, 60, W - 76 - 128 - 44 - 25, 138, old); }
  c.textAlign = 'left'; c.fillStyle = ink; c.font = '32px Latin, Han'; c.fillText(T(`${count(i)} · ${span(i)}`, `${span(i)} · ${count(i)}`), 76, 1372);
  for (const [f, k, l, v] of O) { c.font = f; c.fillStyle = k; c.fillText(l, 76, v); }
  return new Promise((ok, no) => cv.toBlob(b => b ? ok(b) : no(new Error('empty')), 'image/png'));
}
async function save() {
  const i = cur, name = `bay-72-${String(i + 1).padStart(2, '0')}${T('', '-en')}.png`; let b;
  try { b = await picture(i); } catch { return say(T('图没存成，请再试一次。', 'The picture could not be saved. Please try again.')); }
  const f = new File([b], name, { type: 'image/png' });     // a phone shares it, which also offers to save it
  if (matchMedia('(pointer:coarse)').matches && navigator.canShare && navigator.canShare({ files: [f] })) try { return await navigator.share({ files: [f] }); } catch (e) { if (e.name === 'AbortError') return; }
  const url = URL.createObjectURL(b);
  if (!matchMedia('(pointer:coarse)').matches) { const a = document.createElement('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 5e3); return say(T('存好了', 'Saved')); }
  const d = $('#shot'), im = d.querySelector('img'); im.src = url; im.alt = nameOf(i); d.showModal(); d.focus({ focusVisible: false }); d.onclose = () => URL.revokeObjectURL(url);
}
$('#shot button').onclick = () => $('#shot').close();

// ---------- start ----------
const wish = /^#hou-(\d+)$/.exec(location.hash); light(); go(wish && P[wish[1]] ? +wish[1] : today.i);
document.addEventListener('visibilitychange', () => { if (!document.hidden && find(pacific(Date.now())).i !== today.i) location.reload(); });
window.BAY72 = { find, pacific, look, ratio, today, span, picture };      // for the checks
}
