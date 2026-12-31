// Sources. Every page named here was opened on 30 December 2026.
(function () {
  const a = (u, t) => `<a href="${u}">${t}</a>`;
  const src = {
    W: a('https://archive.org/details/chinesecommercia00willuoft', 'Williams, <i>A Chinese Commercial Guide</i>, Canton 1856, pp. 296-297'),
    E: a('https://archive.org/details/localvalueinchin00edki', 'Edkins, <i>Local Value in Chinese Arithmetical Notation</i>, 1886'),
    H: a('https://archive.org/details/in.ernet.dli.2015.70563', 'Hopkins, “The Chinese Numerals”, 1916, pp. 315-321'),
    WW: a('https://dw-media.tkww.hk/epaper/wwp/20211006/a23-1006.pdf', '香港文匯報, 6 October 2021'),
    OC: a('https://hk.on.cc/hk/bkn/cnt/news/20160525/bkn-20160525070008045-0525_00822_001.html', '東網, 25 May 2016'),
    H1: a('https://www.hk01.com/article/52311', '香港01, 7 December 2016'),
    JS: a('http://www.ourjiangsu.com/a/20201009/1602225509323.shtml', '我苏网, 9 October 2020'),
    ZH: a('https://zh.wikipedia.org/wiki/苏州码子', 'zh.wikipedia: 苏州码子'),
    EN: a('https://en.wikipedia.org/wiki/Suzhou_numerals', 'en.wikipedia: Suzhou numerals'),
    YUE: a('https://zh-yue.wikipedia.org/wiki/花碼', 'zh-yue.wikipedia: 花碼'),
    B: a('https://commons.wikimedia.org/wiki/File:盘珠算法末页.png', '《盤珠算法》, 1573'),
    TS: a('https://www.theteochewstore.org/pages/teochew-letters', 'The Teochew Store'),
    YH: a('https://hk.news.yahoo.com/%E7%86%B1%E8%A9%B1-threads-%E8%8A%B1%E7%A2%BC-%E8%93%AE%E9%A6%99%E6%A8%93-232514398.html', 'Yahoo 新聞, 24 November 2025'),
    BR: a('https://www.br-cn.com/static/content/home/focus/2026-05-12/1503809809164670763.html', '侨报网 / 中新网, 12 May 2026'),
    X: a('https://www.news.cn/ent/20260603/b6071acd08374f20971195efb1511155/c.html', '新华网, 3 June 2026'),
    OP: a('https://zh.wikipedia.org/wiki/貝璐', 'zh.wikipedia: 貝璐') + ', ' + a('https://zh.wikipedia.org/wiki/利良奕', '利良奕'),
    PO: a('https://zh.wikipedia.org/wiki/波特啤酒', 'zh.wikipedia: 波特啤酒'),
    QP: a('https://zh.wikipedia.org/wiki/侨批', 'zh.wikipedia: 侨批'),
    U: a('https://www.unicode.org/charts/PDF/U3000.pdf', 'Unicode chart U+3000'),
    US: a('https://www.unicode.org/policies/stability_policy.html', 'stability policy')
  };
  const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  const date = (s) => s.replace(/<\/a>; /g, '</a>；').replace('.</li>', '。</li>').replace(/, (\d+) ([A-Z][a-z]+) (\d{4})/g, (all, d, m, y) => MONTHS.includes(m) ? `，${y}年${MONTHS.indexOf(m) + 1}月${d}日` : all);
  const row = (t, k) => `<li>${t} ${k.map((x) => src[x]).join('; ')}.</li>`;
  window.notes = {
    en: `<p>Two readers read every amount apart from each other, first from cut-out pieces and only then from the whole paper. Both are AI agents, not historians. They agreed on every digit of the letter, the menu, the tax receipt and the two figures of 1827. The first and third of these are also proved by their own sums. The museum’s own transcription of the tax receipt leaves out the last 2 in both figures; it is visible, and 4 percent of the tax is exactly 0.168732. On the bill they first differed on the staff charge (9 or 5), and both read the total as 32 and something before adding up. A third reader read 5 for the staff and 32 and something for the total, so the page leaves the total open. The drawing pad compares strokes by simple geometry inside this page; nothing you draw leaves it.</p>
<p>The letter was photographed in a show case. From the picture we cannot tell whether the sheet is the original or a copy. The sign for “dollar” in the letter is 元, and the total names Hong Kong silver, 港銀.</p>
<h4>Which rule rests on what</h4><ul>${[
      row('Shapes of the ten signs:', ['W', 'E', 'H', 'B']),
      row('6, 7, 8 as five and one, two, three; the abacus:', ['E', 'YUE', 'EN']),
      row('1, 2, 3 take turns standing and lying, loosely:', ['W', 'WW', 'JS', 'H']),
      row('The word below belongs to the first figure:', ['W', 'OC', 'H1', 'WW']),
      row('Zeros at the end are usually dropped after hundreds and thousands, whole tens mostly keep one (90 on the menu), a zero inside is a ring:', ['H', 'ZH', 'W']),
      row('Signs on the back of envelopes, in serial numbers, and in one collection beside the sums. That the main amount is mostly in formal characters is what we saw, not a count:', ['TS', 'WW']),
      row('In use at Lin Heung; its move:', ['OC', 'YH', 'BR']),
      row('The film, over 40 million admissions by 3 June:', ['X']),
      row('公煙 as licensed opium in Hong Kong; porter as 波打:', ['OP', 'PO']),
      row('The Hangzhou mistake:', ['U', 'US'])].join('')}</ul>
<h4>Where sources disagree</h4><p>Which form comes first, standing or lying, varies from writer to writer. Where the 5 and the 9 come from is still argued about. We left both out above.</p>`,
    zh: `<p>每一个数都由两位读者分开读：先看剪下来的小块，再看整张纸。两位都是 AI，不是历史学者。信、菜牌、税单和一八二七年那两个数，每一位都读得一样；信和税单还有纸上自己的总数作证。税单的馆方释文，两个数都漏了最后的“二”；纸上看得见，税额的百分之四也正好是 0.168732。账单上，给伙计的那笔起初读法不同（九毛或五毛）；总数在加总之前，两位都读成三十二块多。第三位读者把给伙计的那笔读成五毛，总数也读成三十二块多，所以总数存疑。手写区只在这个网页里用简单的几何比较笔画，你写的东西不会传出去。</p>
<p>信是隔着展柜拍的，从照片看不出是原件还是复制件。</p>
<h4>哪条说法根据什么</h4><ul>${[
      row('十个数的写法：', ['W', 'E', 'H', 'B']),
      row('6、7、8 是五加一、二、三，和算盘一样：', ['E', 'YUE', 'EN']),
      row('1、2、3 竖横相间，写得不严格：', ['W', 'WW', 'JS', 'H']),
      row('下面的字说的是头一个数：', ['W', 'OC', 'H1', 'WW']),
      row('整百、整千，末尾的零常常不写；整十的数多半留一个（菜牌上的 90）；中间的零画圈：', ['H', 'ZH', 'W']),
      row('码子写在信封背面、编号里，有一批侨批也标在金额旁。主要数目多用大写，是我们看过的情形，没有统计：', ['TS', 'WW']),
      row('莲香的写法和搬迁：', ['OC', 'YH', 'BR']),
      row('电影，到六月三日超过四千万人次：', ['X']),
      row('香港的公烟是持牌专卖的鸦片，波打即 porter：', ['OP', 'PO']),
      row('误写成“杭州”：', ['U', 'US'])].map(date).join('')}</ul>
<h4>说法不一的地方</h4><p>先竖还是先横，各人写法不同。5 和 9 是怎么来的，也还有争论。上面都没有写。</p>`,
    hant: `<p>每一個數都由兩位讀者分開讀：先看剪下來的小塊，再看整張紙。兩位都是 AI，不是歷史學者。信、菜牌、繳稅收據和一八二七年那兩個數，每一位數字都讀得一樣；信和繳稅收據還可以用紙上自己的總數驗算。繳稅收據的館方釋文，兩個數都漏了最後的「二」；紙上看得見，稅銀的百分之四也正好是 0.168732。帳單上，給夥計的那筆起初讀法不同（九毛或五毛）；各項相加之前，兩位都把總數讀成三十二元多。第三位讀者把給夥計的那筆讀成五毛，總數也讀成三十二元多，所以總數存疑。手寫區只在這個網頁裡用簡單的幾何比較筆畫，你寫的東西不會傳出去。</p>
<p>信是隔著展櫃拍的，從照片看不出是原件還是複製品。</p>
<h4>各項說法的根據</h4><ul>${[
      row('十個數的寫法：', ['W', 'E', 'H', 'B']),
      row('6、7、8 是五加一、二、三，和算盤一樣：', ['E', 'YUE', 'EN']),
      row('1、2、3 豎橫相間，寫得不嚴格：', ['W', 'WW', 'JS', 'H']),
      row('下面的字是第一個數字的單位：', ['W', 'OC', 'H1', 'WW']),
      row('整百、整千，末尾的零常常不寫；整十的數多半留一個（菜牌上的 90）；中間的零畫圈：', ['H', 'ZH', 'W']),
      row('花碼、菁仔碼這兩個名稱：', ['ZH', 'YUE', 'H1']),
      row('碼子寫在信封背面、編號裡，有一批僑批也標在金額旁。主要金額多用大寫，是我們看過的情形，沒有統計：', ['TS', 'WW']),
      row('僑批在五邑叫銀信：', ['QP']),
      row('蓮香樓的寫法和搬遷；上環的蓮香居是另一家：', ['OC', 'YH', 'BR', 'H1']),
      row('電影，到六月三日在中國超過四千萬人次：', ['X']),
      row('香港的公煙是持牌專賣的鴉片，波打即 porter：', ['OP', 'PO']),
      row('誤稱為「杭州」：', ['U', 'US'])].map(date).join('')}</ul>
<h4>說法不一的地方</h4><p>先豎還是先橫，各人寫法不同。5 和 9 是怎麼來的，也還有爭論。上面都沒有寫。</p>`
  };
})();
