// The guided tour, stop by stop: first what every language shares, then the words. Words: written by Qwen, criticised by Gemini, checked against papers.js and repaired by hand (tools/tour-words.py).
// box = the piece of the picture that must be in view, small = the same for a phone; cuts = signs cut out of the paper: [picture, box, sign, figure], without a figure the word `cut` stands there; lines = amounts that can be touched.
window.tourStops = [
  { paper: 'letter', box: [0, 0, 2700, 2500] },
  { paper: 'letter', box: [800, 880, 300, 360], digits: [0], frames: [0],
    cuts: [['letter', [866, 960, 78, 108], '2', '2'], ['letter', [944, 960, 78, 108], '5', '5'], ['letter', [856, 1058, 176, 136], '', '']] },
  { paper: 'letter', box: [230, 330, 860, 1960], small: [300, 830, 760, 1470], frames: [0, 1, 2, 3, 4], sum: true },
  { paper: 'menu', box: [0, 0, 1760, 2600], small: [0, 1100, 1760, 1500], lines: [2], open: 2, quiet: true,
    cuts: [['menu', [1126, 2132, 72, 196], '7', '7'], ['menu', [1198, 2146, 92, 160], '5', '5']] },
  { paper: 'menu', box: [0, 2040, 1760, 500], lines: [0, 1, 2, 3, 4, 5, 6, 7], known: [2],
    cuts: [['menu', [984, 2112, 60, 192], '8', '8']] },
  { paper: 'tax', box: [0, 0, 1320, 2160], small: [300, 1000, 600, 820], lines: [0, 1, 2], open: 2 },
  { paper: 'bill', box: [0, 0, 1000, 1720], small: [200, 775, 700, 805], lines: 'all', open: 1 },
  { own: true }
];
window.tourWords = {
zh: {
  prev: '上一步', skip: '跳过', source: '图片出处', guide: '导览', num: '打一个价钱', other: ['en', 'English'],
  more: '完整的页面里还有这些', all: '看完整的页面', comma: '，', tax: '税额', total: '32 元多 <small>未定</small>', copy: '从照片看不出是原件还是复制件。', written: (v) => `${v} 元，用苏州码子写`,
  stops: [
    { next: '看看每人捐了多少', alt: '一封毛笔写的信，竖排，从右往左',
      say: ['这是 1925 年 10 月 17 日的一封信。写信的人叫伍耀初，他和四个同乡都在外地，凑了一笔钱汇回村里，给打更和团防用。', '图可以放大，拖着细看。'] },
    { ask: '看答案', next: '看另外四个人', alt: '信里的一处墨迹：两竖，一个开口的圈，下面写着十元',
      q: ['这是第一个人捐的钱。上面是数字，下面写着“十元”。', '先自己认认看，是多少？'], big: ['25', '元'], cut: '十元',
      say: ['两竖是 2，开口的圈是 5。下面写着“十元”，是说头一个数是几十：两个十，再加 5。'] },
    { next: '看一块菜牌', alt: '信上的名单和总数',
      say: ['另外四个人也是 25。上排最左边那个，就是写信的伍耀初自己。', '再往左一行是总数，用的是大写：壹佰弍拾伍元。五个 25，正好 125。', '这种数字叫苏州码子，也叫花码。从前的铺子拿它记账，用了几百年。'] },
    { next: '自己读别的价钱', alt: '红色菜牌，八样菜，价钱写在最下面',
      say: ['香港莲香居墙上的菜牌，2016 年拍的。八样素菜，价钱写在最下面。', '框里是甜梅菜蒸豆腐，75 元，5 和信上的一样。7 是上面一短竖，下面两横：短竖当 5，一横当 1，跟算盘上面一颗珠子当 5 是一个道理。'] },
    { next: '看一张缴税收据', alt: '菜牌最下面一排，八个价钱',
      say: ['剩下七个价钱自己读读看，点一下就有答案。短竖下面三横是 8。', '最右边那个有两个没见过的数，先猜猜。'],
      notes: { 0: '一横下面一个叉是 9，圆圈是 0。' } },
    { next: '看一张酒席账单', alt: '蓝色印刷的缴税收据，有红印和毛笔字',
      say: ['这是 1894 年台湾新竹的一张缴税收据。税是 4.2183 两银子，用大写盖在上面。书吏拿毛笔添了一笔 4% 的城工捐，再写总数。', '最左边的框里就是总数，算到一两银子的百万分之一，一个数都没错。叉是 4，三竖是 3。'],
      notes: { 0: '大写是“肆两弍钱壹分捌厘叁毛”。', 1: '正好是税额的 4%。下面写的是“钱”，十钱一两，所以是 0.168732 两。', 2: '最后的 2 横着写，免得和前面的三竖连成一片。' } },
    { next: '写一个自己的价钱', alt: '橙色印刷的酒楼账单，用毛笔填的数目',
      say: ['香港广州酒家的一张酒席账，大约是 1910 到 1920 年代的。有洋酒、炮台烟、麻雀牌，还有一把电风扇。瓜子没收钱，画了个圆圈。', '点哪一笔都能放大看，“毛”就是一角。最左边的总数还没有读定。'],
      notes: { 1: '一竖是 1。3 本来是三竖，挨着 1 会看成四竖，就横过来写了。', 5: '看笔画像 8 毛，也可能是 7 毛。', 7: '短竖下面一横是 6。', 9: '像 5 毛，也可能是 9 毛。', 12: '这里写的是普通的“四”。',
        16: '墨迹像 32 块多。各项加起来是 32.70 到 33.20 元，差在电风扇和给伙计的那两笔。要等懂旧账的人来看。' } },
    { own: '36.5', say: ['打一个价钱进去，比如今天的午饭，就能看到它用苏州码子怎么写。', '香港现在还有少数店铺和酒楼这样写价钱。'],
      links: [['h2', '十个数的写法'], ['h5', '用手指写一个，让它认'], ['rent', '一张 1827 年的收据，到现在没读懂'], ['notes', '怎么读出来的，哪些拿不准']] }
  ]
},
en: {
  prev: 'Back', skip: 'Skip', source: 'Picture source', guide: 'Tour', num: 'Type a price', other: ['zh', '中文'],
  more: 'Also on the full page', all: 'See the full page', comma: ', ', tax: 'The tax', total: 'Over 32 <small>not settled</small>', copy: ' The photo does not show whether this is the original or a copy.', written: (v) => `${v} dollars, written in Suzhou numerals`,
  stops: [
    { next: 'See what each of them gave', alt: 'A letter written with a brush, in columns from right to left',
      say: ['Wu Yaochu (伍耀初) wrote this letter on 17 October 1925. Wu and four others from the same village were living away from home. They put money together and sent it back, for the night watch and the village guard.', 'You can enlarge the picture and drag it around.'] },
    { ask: 'Show the answer', next: 'See the other four', alt: 'Ink from the letter: two uprights, a loop open at the top, and two characters below',
      q: ['This is what the first of them gave. The two signs on top are figures, and the characters below, 十元, say tens of dollars.', 'How much is it? The figure on the left can be guessed.'], big: ['25', 'Hong Kong dollars'], cut: 'tens of dollars',
      say: ['Two uprights are 2, and the loop, open at the top, is 5. Below them, 十 is ten and 元 is dollars. The ten belongs to the first figure: two tens, then 5.'] },
    { next: 'See a menu', alt: 'The names and the sum in the letter',
      say: ['The other four gave 25 as well. The one at the far left of the upper row is from Wu Yaochu, who wrote the letter.', 'The sum stands further left in long formal characters, 壹佰弍拾伍元: 125 dollars, which is five times 25.', 'The short signs are called Suzhou numerals, or huama. Chinese shops kept their books in them for centuries.'] },
    { next: 'Read the other prices', alt: 'A red menu board with eight dishes, the prices at the foot',
      say: ['This menu hung in Lin Heung Kui, a Hong Kong restaurant, in 2016. Its eight vegetable dishes have their prices at the foot.', 'In the frame is steamed tofu with sweet preserved greens, 75 dollars. The 5 is the same as in the letter. 7 is a short upright over two bars: the upright counts five, each bar one, as on an abacus.'] },
    { next: 'See a tax receipt', alt: 'The foot of the menu, eight prices',
      say: ['Read the other seven prices yourself, and touch one to see the answer. A short upright over three bars is 8.', 'The one at the far right has two signs you have not met yet. Have a guess first.'],
      notes: { 0: 'A cross under a bar is 9, and a ring is 0.' } },
    { next: 'See a dinner bill', alt: 'A tax receipt printed in blue, with red seals and brush writing',
      say: ['This 1894 tax receipt is from Hsinchu, Taiwan. The tax, 4.2183 taels of silver, is stamped in formal characters. With a brush the clerk added 4% for the city works and wrote the sum at the far left.', 'The sum is right to a millionth of a tael. A cross is 4, and three uprights are 3.'],
      notes: { 0: 'These are formal characters. They read 4 taels, then 2, 1, 8, 3.', 1: 'This is exactly 4% of the tax. The unit written below it is a tenth of a tael, so it comes to 0.168732 taels.', 2: 'The last 2 lies flat, so that it does not run into the three uprights before it.' } },
    { next: 'Write your own price', alt: 'A restaurant bill printed in orange, the amounts filled in with a brush',
      say: ['This dinner bill is from the Canton Restaurant in Hong Kong, about the 1910s or 1920s. It lists foreign spirits, cigarettes, a mah-jong set, even an electric fan. The melon seeds were free, so they got a ring.', 'Touch any amount to enlarge it. 毛 means ten cents. The total at the far left is not settled.'],
      notes: { 1: 'One upright is 1. Three more beside it would look like four, so here the 3 lies flat.', 5: 'The strokes look like an 8, though it could be a 7.', 7: 'A short upright over one bar is 6.', 9: 'It looks like a 5, though it could be a 9.', 12: 'Here the clerk wrote the ordinary character for four, 四.',
        16: 'The ink looks like 32 and something. The lines make 32.70 to 33.20 dollars, depending on how the fan and the staff charge are read. Someone who knows old accounts should look at it.' } },
    { own: '36.50', say: ['Type a price, today’s lunch for example, and see it written in Suzhou numerals.', 'A few shops and restaurants in Hong Kong still write their prices this way.'],
      links: [['h2', 'How to write all ten signs'], ['h5', 'Draw one and let the page read it'], ['rent', 'A receipt from 1827, still not worked out'], ['notes', 'How it was read, and what is in doubt']] }
  ]
}
};
