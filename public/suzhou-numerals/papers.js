// The papers. `tag` moves the small figure on the picture sideways where two would touch; `under` puts it below the frame, where it hides no writing. Boxes are in pixels of the picture named by `img`. `at` = where each figure stands (x centre).
window.papers = {
  letter: {
    img: 'img/letter.webp', w: 2700, h: 2500,
    lines: [
      { box: [860, 945, 175, 245], at: [[909, 965, '2'], [986, 962, '5']] },
      { box: [702, 938, 175, 245], at: [[750, 955, '2'], [826, 950, '5']] },
      { box: [552, 938, 162, 232], at: [[602, 952, '2'], [668, 942, '5']] },
      { box: [858, 2030, 168, 235], at: [[909, 2042, '2'], [978, 2038, '5']] },
      { box: [706, 2032, 160, 235], at: [[757, 2042, '2'], [822, 2038, '5']] }
    ],
    sum: [322, 1548, 210, 632]
  },
  menu: {
    img: 'img/menu.webp', w: 1760, h: 2600, dark: true,
    lines: [
      { box: [1562, 2160, 175, 325], v: '90', at: [[1610, '9'], [1675, '0']], en: 'Four-treasure soup', zh: '四寶如意素羹' },
      { box: [1368, 2150, 170, 340], v: '85', at: [[1415, '8'], [1493, '5']], en: 'Enoki mushroom and sweetcorn soup', zh: '金菇粟米羹', hant: '金菇粟米羹（粟米即玉米）' },
      { box: [1108, 2120, 190, 360], v: '75', at: [[1165, '7'], [1240, '5']], en: 'Steamed tofu with sweet preserved greens', zh: '甜梅菜蒸豆腐' },
      { box: [875, 2085, 180, 390], v: '78', at: [[940, '7'], [1014, '8']], en: 'Young greens in broth with yam and goji', zh: '鮮淮山杞子浸菜苗' },
      { box: [650, 2095, 190, 385], v: '88', at: [[712, '8'], [768, '8']], en: 'Bamboo fungus with mixed vegetables', zh: '竹笙羅漢齋' },
      { box: [420, 2105, 180, 385], v: '75', at: [[474, '7'], [545, '5']], en: 'Two mushrooms fried with greens', zh: '碧綠炒双菇' },
      { box: [212, 2135, 180, 355], v: '75', at: [[262, '7'], [345, '5']], en: 'Simmered celery', zh: '伴水煮芹香' },
      { box: [4, 2150, 196, 345], v: '75', at: [[55, '7'], [143, '5']], en: 'Fresh mushrooms over seasonal greens', zh: '鮮菇扒時蔬' }
    ]
  },
  tax: {
    img: 'img/tax.webp', w: 1320, h: 2160, wide: true,
    lines: [
      { id: 'formal', box: [648, 1122, 204, 668], v: '4.2183', formal: true },
      { id: 'levy', under: true, box: [486, 1240, 132, 122], zoom: [490, 1246, 122, 62], v: '1.68732', at: [[500, '1'], [514, '6'], [533, '8'], [549, '7'], [573, '3'], [597, '2']] },
      { id: 'all', under: true, tag: -26, box: [328, 1044, 176, 150], zoom: [334, 1048, 160, 72], v: '4.387032', at: [[358, '4'], [383, '3'], [406, '8'], [424, '7'], [440, '0'], [457, '3'], [477, '2']] }
    ]
  },
  bill: {
    img: 'img/bill.webp', w: 1000, h: 1720,
    lines: [
      { box: [800, 1358, 92, 122], v: '20.20', at: [[816, '2'], [836, '0'], [854, '2']], en: 'The dinner, one table', zh: '菜，一席', hant: '菜，一席' },
      { box: [724, 838, 88, 86], v: '1.30', at: [[737, '1'], [762, '3']], en: 'Tea for nine', zh: '茶（印作“嚴茶”），九位', hant: '茶（印作「嚴茶」），九位' },
      { box: [604, 850, 78, 78], v: '3.20', at: [[622, '3'], [643, '2']], en: 'Foreign spirits, one bottle. A name is brushed over the print', zh: '洋酒，一支（印字上另写了三个字）', hant: '洋酒，一支（印字上另寫了三個字）' },
      { box: [488, 856, 68, 58], v: '0.90', at: [[509, '9']], en: 'Porter, a dark beer, one bottle', zh: '波打酒（一种黑啤酒），一支', hant: '波打酒（一種黑啤酒），一支' },
      { box: [372, 854, 66, 60], v: '2.00', at: [[387, '2']], en: 'Cigarettes', zh: '炮台烟', hant: '炮台烟（香煙）' },
      { box: [250, 858, 72, 62], v: '0.80', alt: '0.70', at: [[277, '8?']], en: 'Electric fan, one', zh: '电风扇，一把', hant: '電風扇，一把', note: 'fan' },
      { box: [734, 1172, 52, 50], v: '0.00', at: [[757, '0']], en: 'Melon seeds, free', zh: '瓜子，不收钱', hant: '瓜子，不收錢' },
      { box: [664, 1168, 70, 66], tag: 12, v: '0.60', at: [[684, '6']], en: 'Fruit', zh: '生果', hant: '生菓（水果）' },
      { box: [606, 1178, 68, 68], tag: -5, v: '0.65', at: [[628, '6'], [650, '5']], en: 'Soft drinks, one large, three small', zh: '汽水，一大三小', hant: '汽水，一大三小' },
      { box: [492, 1178, 60, 54], v: '0.50', alt: '0.90', at: [[513, '5?']], en: 'For the staff', zh: '下栏（给伙计的）', hant: '下欄（給夥計的）', note: 'staff' },
      { box: [380, 1172, 54, 58], v: '0.10', at: [[390, '1']], en: 'Newspaper', zh: '报纸', hant: '報紙' },
      { box: [730, 1480, 78, 80], v: '1.30', at: [[745, '1'], [768, '3']], en: 'Probably opium, then sold in Hong Kong under government licence', zh: '公烟，多半是当时香港持牌专卖的鸦片', hant: '公烟，多半是當時香港持牌專賣的鴉片' },
      { box: [670, 1484, 66, 74], tag: 6, v: '0.40', at: [[701, '4']], en: 'Mah-jong set', zh: '麻雀牌', hant: '麻雀牌（麻將）', note: 'four' },
      { box: [610, 1480, 66, 76], tag: -7, v: '0.15', at: [[624, '1'], [645, '5']], en: 'Dried beef', zh: '牛肉干', hant: '牛肉乾' },
      { box: [478, 1490, 78, 66], v: '0.60', at: [[501, '6']], en: 'Added by hand, perhaps playing cards', zh: '手写加上的一项，像是“卜架”，也许是扑克牌', hant: '手寫加上的一項，像是「卜架」，也許是撲克牌' },
      { box: [378, 1490, 58, 70], v: '0.10', at: [[390, '1']], en: 'Paid out for the guest: honey and honeysuckle, it seems', zh: '代客人垫付，像是蜜糖和银花（金银花）', hant: '代客人墊付，像是蜜糖（蜂蜜）和銀花（金銀花）' },
      { box: [214, 1156, 126, 136], v: '32 ?', total: true, at: [[238, '3'], [266, '2?']], en: 'All together', zh: '合共', hant: '合共', note: 'total' }
    ]
  },
  rent: {
    img: 'img/rent.webp', w: 1080, h: 2020,
    lines: [{ under: true, box: [420, 552, 108, 156], v: '38 ?', at: [[455, '3'], [494, '8']], id: 'rent' }]
  }
};
// How each sign looks on the papers: picture, box, where.
window.seen = {
  1: [['bill', [734, 1482, 22, 46]]], 2: [['letter', [710, 952, 84, 96]]],
  3: [['rent', [424, 558, 54, 94]]], 4: [],
  5: [['letter', [784, 946, 80, 104]], ['menu', [106, 2166, 84, 170]]], 6: [['bill', [480, 1492, 40, 44]]],
  7: [['menu', [4, 2150, 88, 158]], ['menu', [420, 2110, 82, 215]]], 8: [['menu', [1382, 2156, 66, 180]], ['rent', [472, 558, 54, 80]]],
  9: [['menu', [1568, 2170, 76, 170]]], 0: [['menu', [1642, 2220, 68, 90]], ['bill', [738, 1174, 44, 46]]]
};
