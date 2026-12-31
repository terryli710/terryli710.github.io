// The way back: a small link at the top left of every project page that is part of this site (bay-72, seeds, ...).
// astro.config.mjs puts this file into those pages at build time, so a new one gets it by itself. Colours and type are the page's own.
(function () {
  const root = document.documentElement, a = document.createElement('a'), css = document.createElement('style');
  a.id = 'way-home';
  css.textContent = `
#way-home{position:absolute;z-index:30;left:max(12px,env(safe-area-inset-left));top:max(12px,env(safe-area-inset-top));display:flex;align-items:center;gap:6px;padding:7px 13px 7px 10px;border-radius:17px;font-size:14px;line-height:20px;font-weight:400;letter-spacing:0;white-space:nowrap;text-decoration:none;color:var(--way-ink);background:color-mix(in srgb,var(--way-ground) 92%,transparent);-webkit-tap-highlight-color:transparent}
#way-home::after{content:"";position:absolute;inset:-5px}
#way-home svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round;transition:transform .2s cubic-bezier(.2,.8,.3,1)}
#way-home:hover svg{transform:translateX(-2px)}
#way-home:focus-visible{outline:2px solid currentColor;outline-offset:2px}
:root:has(#tour:not([hidden])) #way-home{position:fixed}      /* a guided tour covers the window, wherever the page behind stands */
/* xuanji on a phone: every character of the square can be touched, so it starts below the link */
@media (max-width:900px),(max-width:1040px) and (orientation:portrait){main:has(>#cloth){padding-top:calc(max(12px,env(safe-area-inset-top)) + 32px)}}
#year .top{margin-left:calc(var(--way-w,0px) + 8px)}      /* bay-72 has its own two buttons in this corner */
@media (prefers-reduced-motion:reduce){#way-home svg{transition:none}}
@media print{#way-home{display:none}}`;
  const clear = (c) => !c || c === 'transparent' || /,\s*0\)$|\/\s*0\)$/.test(c);
  // the ground and the ink of what is on the screen now: the open tour, else the page
  function look() {
    const zh = !/^en/i.test(root.lang), on = [document.querySelector('#tour:not([hidden])'), document.body, root].filter(Boolean);
    const g = on.find((e) => !clear(getComputedStyle(e).backgroundColor));
    a.style.setProperty('--way-ground', g ? getComputedStyle(g).backgroundColor : 'Canvas');
    a.style.setProperty('--way-ink', getComputedStyle(g || document.body).color);
    if (a.dataset.zh === String(zh)) return;
    a.dataset.zh = zh; a.href = zh ? '/zh/' : '/'; a.lang = zh ? 'zh-Hans' : 'en';
    a.innerHTML = '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M12 7H2M6 3 2 7l4 4"/></svg><span></span>';
    a.lastChild.textContent = zh ? '主页' : 'Home';
    a.title = zh ? '回到主页' : 'Back to the home page';
    root.style.setProperty('--way-w', a.offsetWidth + 'px');
    dispatchEvent(new Event('way-home'));      // suzhou-numerals moves its pictures aside
  }
  document.head.append(css); document.body.prepend(a); look();
  const see = new MutationObserver(look), tour = document.getElementById('tour');
  for (const e of [root, document.body]) see.observe(e, { attributes: true, attributeFilter: ['lang', 'class', 'data-theme', 'data-look', 'data-night'] });
  if (tour) see.observe(tour, { attributes: true, attributeFilter: ['hidden'] });
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change', look);
})();
