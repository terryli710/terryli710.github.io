// site.ts - everything the pages say, except the blog posts.
// Each text is [English, Chinese] through t(). Put new text here, not in a page.
import { me } from "./me";
import { t, both, type L } from "./i18n";

export const site = {
  url: "https://terryli710.github.io",
  name: t("Yiheng Li", "李易恒"),
  description: t(
    "This site contains papers, projects, blog posts and photographs by Yiheng Li (李易恒), a researcher at Stanford Medicine working on multimodal fusion and foundation models for 3D medical imaging.",
    "李易恒（Yiheng Li）是斯坦福医学院的研究人员，研究方向为面向三维医学影像的多模态融合与基础模型，本站收录他的论文、项目、博客文章和照片。",
  ),
};

/** schema.org Person: tells a search engine that these profiles are one person. */
export const person = {
  "@context": "https://schema.org",
  "@type": "Person",
  name: "Yiheng Li",
  alternateName: "李易恒",
  url: site.url,
  jobTitle: "Research Scientist, AI",
  affiliation: { "@type": "Organization", name: "Stanford University School of Medicine" },
  email: `mailto:${me.email}`,
  sameAs: [me.github, me.linkedin, me.scholar, me.stanford, me.orcid],
};

export const nav = [
  { href: "/research/", label: t("Research", "研究") },
  { href: "/projects/", label: t("Projects", "项目") },
  { href: "/blog/", label: t("Blog", "博客") },
  { href: "/photos/", label: t("Photos", "摄影") },
  { href: "/cv/", label: t("CV", "履历") },
];

export const links: { label: L; href: string }[] = [
  { label: both("GitHub"), href: me.github },
  { label: t("Google Scholar", "谷歌学术"), href: me.scholar },
  { label: t("LinkedIn", "领英"), href: me.linkedin },
  { label: t("Stanford", "斯坦福主页"), href: me.stanford },
  { label: both("ORCID"), href: me.orcid },
];

export const ui = {
  email: t("Email", "邮箱"),
  switch: t("中文", "English"),
  toNight: t("Night mode", "夜间模式"),
  toDay: t("Day mode", "白天模式"),
  allPapers: t("Papers and talks", "论文和讲座"),
  allProjects: t("All projects", "全部项目"),
  allPosts: t("All posts", "全部文章"),
  allPhotos: t("All photos", "全部照片"),
  post: t("Post", "博客文章"),
  more: t("Other papers", "其他论文"),
  abstracts: t("Conference abstracts", "会议摘要"),
  papers: t("Papers", "论文"),
  talks: t("Talks", "讲座"),
  resume: t("Résumé (PDF)", "简历（PDF）"),
  experience: t("Experience", "经历"),
  education: t("Education", "教育"),
  openSource: t("Open source", "开源"),
  teaching: t("Talks and teaching", "讲座和教学"),
  review: t("Peer review", "审稿"),
  skills: t("Skills", "技能"),
  contents: t("Contents", "目录"),
  older: t("Older", "上一篇"),
  newer: t("Newer", "下一篇"),
  copy: t("Copy", "复制"),
  copied: t("Copied", "已复制"),
  close: t("Close", "关闭"),
  prevPhoto: t("Previous", "上一张"),
  nextPhoto: t("Next", "下一张"),
  early: (n: number) => t(`Early notes, 2020-2021 (${n})`, `还有 ${n} 篇 2020-2021 年的英文课程笔记`),
  missing: t("Page not found", "没有这个页面"),
  missingText: t(
    "There’s no page at this address, so try the [home page](/).",
    "这个地址没有对应的页面，你可以前往[首页](/zh/)。",
  ),
};

// The first paragraphs of the home page. [text](address) is a link; an address
// that starts with / is a page of this site and gets /zh in front in Chinese.
export const intro: { en: string[]; zh: string[] } = {
  en: [
    "I’m a research scientist in [Olivier Gevaert’s lab](https://med.stanford.edu/gevaertlab.html) at [Stanford Medicine](https://med.stanford.edu/). My research focuses on multimodal fusion and medical imaging. I work on [foundation models for 3D medical imaging](/research/).",
    "I spent two years at [Subtle Medical](https://subtlemedical.com/) working on 3D MRI registration. Before that, I did my master’s in biomedical informatics at Stanford.",
    "Outside work, I do small projects. I built [Task Card](https://community.obsidian.md/plugins/task-card), a plugin for managing tasks in Obsidian.",
  ],
  zh: [
    "我在[斯坦福医学院](https://med.stanford.edu/)的 [Gevaert 实验室](https://med.stanford.edu/gevaertlab.html)做[三维医学影像的基础模型](/research/)。我的主要研究方向为多模态融合和医学影像。",
    "之前我在 [Subtle Medical](https://subtlemedical.com/) 做了两年三维 MRI 配准。再往前，我在斯坦福读硕士，学的是生物医学信息学。",
    "工作之外我也做些小项目。[Task Card](https://community.obsidian.md/plugins/task-card) 是我做的 Obsidian 任务插件。",
  ],
};

export interface Project {
  /** Files in public/img/projects/, each a whole window of 1400x1063. */
  img: L;
  /** The project has its own dark look: <img>-night.webp exists as well. */
  night?: boolean;
  name: L;
  line: L;
  note?: L;
  go: { label: L; href: L }[];
  /** Also on the home page. */
  home?: boolean;
}

const open = (en: string, zh = en) => [{ label: t("Open", "打开"), href: t(en, zh) }];

export const projects: Project[] = [
  {
    img: both("taskcard"),
    night: true,
    home: true,
    name: both("Task Card"),
    line: t(
      "This Obsidian plugin displays Markdown checkbox tasks as cards editable in place, with projects, subtasks and a weekly view. Tasks stay as text in notes.",
      "Obsidian 插件，可在卡片上直接编辑笔记中的勾选任务，支持项目、子任务和周视图。",
    ),
    note: t("4,000+ downloads", "4,000+ 次下载"),
    go: [
      { label: t("Install", "安装"), href: both("https://community.obsidian.md/plugins/task-card") },
      { label: t("Code", "代码"), href: both("https://github.com/terryli710/Obsidian-TaskCard") },
    ],
  },
  {
    // public/bay-72/ is the output of its own project: change it there and copy it over.
    img: t("bay-en", "bay-zh"),
    night: true,
    home: true,
    name: t("Seventy-two seasons of the Bay Area", "湾区七十二候"),
    line: t(
      "For each of the traditional Chinese calendar’s 72 roughly five-day periods, the page illustrates a San Francisco Bay Area plant or animal selected from observation records.",
      "网页按传统历法的七十二候编排，每候约五天，各绘一种观察记录中的旧金山湾区动植物。",
    ),
    go: open("/bay-72/?lang=en", "/bay-72/?lang=zh"),
  },
  {
    // public/tromso/ is the output of its own project: change it there and copy it over.
    img: t("tromso-en", "tromso-zh"),
    night: true,
    home: true,
    name: t("Tromsø, now", "特罗姆瑟，现在"),
    line: t(
      "The view over Tromsø in northern Norway from the top of the cable car, in the light and weather it has right now. You can look around, zoom in to the boats in the harbour, or pick another hour of the day.",
      "从缆车山顶看挪威北部的特罗姆瑟，天色和天气跟着那里走。可以左右看，放大到港口里的船，也可以换一个钟点。",
    ),
    go: open("/tromso/?lang=en", "/tromso/?lang=zh"),
  },
  {
    // public/seeds/ is the output of its own project: change it there and copy it over.
    img: t("seeds-en", "seeds-zh"),
    night: true,
    home: true,
    name: t("With medical images, is AI too sure of itself?", "对于医学影像，AI 会不会过度“确信”？"),
    line: t(
      "This interactive page uses a CT scan of a box of sunflower seeds as an example. As the image gets noisier, five AI models try to find the emptiest seed and report how sure they are.",
      "这个互动页面以一盒瓜子的 CT 扫描图像为例。随着图像噪声增大，五个 AI 模型尝试找出最空的一颗瓜子，并给出各自的置信度。",
    ),
    go: open("/seeds/?lang=en", "/seeds/?lang=zh"),
  },
  {
    // The pictures must not give away an answer of the task: this case is not one of its ten.
    img: t("nodule-en", "nodule-zh"),
    name: both("lung-nodule-followup"),
    line: t(
      "A task we contributed to Terminal-Bench-Science. The picture shows the annotation tool we made for it.",
      "我们为 Terminal-Bench-Science 贡献的题目。图中是我们为它做的标注工具。",
    ),
    note: t("CT: NLST, NCI Imaging Data Commons, CC BY 4.0", "CT 来自 NLST（NCI Imaging Data Commons），CC BY 4.0"),
    go: [{ label: t("See the task", "看题目"), href: both("https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/life-sciences/medicine/lung-nodule-followup") }],
  },
  {
    // Drawn with made-up data, for the same reason.
    img: t("methyl-en", "methyl-zh"),
    night: true,
    name: both("lung-methylation-silencing"),
    line: t("A task we contributed to Terminal-Bench-Science.", "我们为 Terminal-Bench-Science 贡献的题目。"),
    go: [{ label: t("See the task", "看题目"), href: both("https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/life-sciences/biology/lung-methylation-silencing") }],
  },
  {
    img: t("xuanji-en", "xuanji-zh"),
    night: true,
    home: true,
    name: t("Xuanji Tu, a poem woven as a square", "璇玑图"),
    line: t(
      "The page shows how to read an old Chinese poem of 841 characters, woven as a square and said to be by Su Hui, who lived in the 4th century. You can then draw a thread across the characters to find other poems.",
      "璇玑图是一幅 841 字的方图，相传为四世纪的苏蕙所织，往不同方向读是不同的诗。网页先讲怎么读，之后可以自己拉线找诗。",
    ),
    go: open("/xuanji/?lang=en&tour=1", "/xuanji/?lang=zh"),
  },
  {
    img: t("suzhou-en", "suzhou-zh"),
    name: t("Suzhou numerals", "苏州码子"),
    line: t(
      "Chinese shops wrote prices and accounts in these figures for centuries. A guided tour of eight stops shows them on old papers: a 1925 letter, a Hong Kong menu, an 1894 tax receipt and a dinner bill. Type a price at the end to see it written.",
      "从前中国的店铺用这种数字标价、记账，用了几百年。网页分八站，看旧纸上的实例：1925 年寄钱回家的信、香港的菜牌、1894 年的缴税收据和一张酒席账。最后可以输入一个价钱，看它怎么写。",
    ),
    go: open("/suzhou-numerals/?lang=en", "/suzhou-numerals/?lang=zh"),
  },
  {
    img: t("bamboo-en", "bamboo-zh"),
    name: t("A Ten Bamboo Studio print", "十竹斋的一张版画"),
    line: t(
      "Each press on an empty sheet adds one colour to a print of citrons or litchis from a fruit album published in Nanjing in 1633. How the colours were divided among the blocks is the page’s own reconstruction.",
      "在空白的纸上每按一次，就印上一种颜色，最后印成 1633 年南京出版的果谱里的香橼或荔枝。颜色怎么分版是推测的。",
    ),
    go: open("/ten-bamboo/?lang=en", "/ten-bamboo/?lang=zh"),
  },
  {
    img: t("lineage-en", "lineage-zh"),
    name: t("Scholar Lineage", "学术世系"),
    line: t(
      "Given a scholar’s name, the site draws their doctoral advisors and earlier generations of advisors going back centuries. It uses data from Wikidata.",
      "输入学者姓名后，网站用 Wikidata 数据画出博士导师谱系，逐代向上追溯数百年。",
    ),
    go: open("https://scholar-lineage.pages.dev/", "https://scholar-lineage.pages.dev/?lang=zh"),
  },
  {
    img: both("lab"),
    name: both("lab-finder"),
    line: t(
      "The site maps 20 labs that published on your research question in the past year. It marks labs with active NIH grants.",
      "输入研究问题后，地图列出近一年发表相关论文的 20 家实验室，并标出仍获 NIH 资助的实验室。",
    ),
    go: open("https://lab-finder.pages.dev/"),
  },
];

export interface Paper {
  year: string;
  title: L;
  /** Authors in the order of the paper; "Y. Li" is set in bold. On the CV page only. */
  by?: string;
  venue: L;
  /** Volume and pages, or the preprint number. On the CV page only. */
  cite?: string;
  href: string;
  line?: L;
  /** Other places to read it: a preprint, the code. */
  more?: { label: L; href: string }[];
  /** The blog post about it, without -zh. */
  post?: string;
  /** Also on the home page. */
  home?: boolean;
}

const arxiv = (id: string) => ({ label: t("arXiv", "arXiv 预印本"), href: `https://arxiv.org/abs/${id}` });
const code = (href: string) => ({ label: t("Code", "代码"), href });

export const papers: Paper[] = [
  {
    // Title and numbers follow the second version of the preprint (24 October 2026).
    year: "2025",
    title: t(
      "Benchmarking classification tasks of chest X-ray AI across multinational public and private datasets: a retrospective diagnostic accuracy study",
      "基于多国公开与非公开数据集的胸部 X 线 AI 分类任务基准评估：回顾性诊断准确性研究",
    ),
    by: "Q. Xu, Y. Li, W. Zhao, …, O. Gevaert",
    venue: t("arXiv preprint", "arXiv 预印本"),
    cite: "2505.16027",
    href: "https://arxiv.org/abs/2505.16027",
    home: true,
    line: t(
      "We tested ten published chest X-ray classification models on 12 datasets from six countries. With sensitivity fixed at 95%, even the best models correctly classified only about a third of the exams without the finding as negative, and most models performed worse on hospital datasets than on public benchmarks.",
      "我们在来自六个国家的 12 个数据集上测试了 10 个已发表的胸片分类模型。灵敏度固定为 95% 时，即使表现最好的模型也只能将约三分之一实际无该征象的检查正确判为阴性，而大多数模型在医院数据集上的表现比在公开基准数据集上差。",
    ),
    post: "cxr-benchmark",
  },
  {
    year: "2025",
    title: t(
      "Enhancing glaucoma detection through supervised pre-training with intermediate phenotypes: a multi-institutional study",
      "以中间表型做有监督预训练，提升青光眼检测：多中心研究",
    ),
    by: "Y. Li, F. Carrillo-Perez, A. M. Al Owaifeer, M. Alawad, O. Gevaert",
    venue: t("medRxiv preprint", "medRxiv 预印本"),
    cite: "2025.04.22.25326210",
    home: true,
    href: "https://doi.org/10.1101/2025.04.22.25326210",
    line: t(
      "Pre-training on a clinically meaningful marker, the vertical cup-to-disc ratio, then transferring to six independent cohorts.",
      "用临床上有意义的中间指标（垂直杯盘比）做预训练，再迁移到六个独立队列。",
    ),
  },
  {
    year: "2025",
    title: t(
      "Comparative analysis of machine learning models for lung cancer mutation detection and staging using 3D CT scans",
      "用三维 CT 检测肺癌突变和分期：机器学习模型的比较",
    ),
    by: "Y. Li, F. Carrillo-Perez, M. Alawad, O. Gevaert",
    venue: t("arXiv preprint", "arXiv 预印本"),
    cite: "2505.22592",
    href: "https://arxiv.org/abs/2505.22592",
    home: true,
    line: t(
      "We compared two models using 3D CT scans of lung nodules from two cohorts. The model pre-trained on tumor images was better at detecting KRAS and EGFR mutations, and the self-supervised model performed well on T staging.",
      "我们用两个队列的肺结节三维 CT 影像比较了两种模型。在肿瘤影像上预训练的模型更善于检出 KRAS 和 EGFR 突变，自监督模型在 T 分期任务中表现良好。",
    ),
  },
  {
    year: "2024",
    title: t("A 3D lung lesion variational autoencoder", "三维肺部病灶变分自编码器"),
    by: "Y. Li, C. Y. Sadée, F. Carrillo-Perez, H. M. Selby, A. H. Thieme, O. Gevaert",
    venue: both("Cell Reports Methods"),
    cite: "4(2): 100695",
    home: true,
    href: "https://doi.org/10.1016/j.crmeth.2024.100695",
    line: t(
      "A 3D variational autoencoder learned lung lesion features from CT scans without outcome labels, and those features held up against radiomics for predicting clinical outcomes.",
      "一个 3D 变分自编码器在不使用结局标签的情况下，从 CT 影像中学到了肺部病灶的特征。在预测临床结局时，这些特征的表现和影像组学相当。",
    ),
    post: "lung-lesion-vae",
  },
  {
    year: "2023",
    title: t(
      "Machine-learning-based head impact subtyping based on the spectral densities of the measurable head kinematics",
      "基于可测头部运动学量的谱密度与机器学习的头部撞击亚型划分",
    ),
    by: "X. Zhan, Y. Li, Y. Liu, …, D. B. Camarillo",
    venue: both("Journal of Sport and Health Science"),
    cite: "12(5): 619-629",
    href: "https://doi.org/10.1016/j.jshs.2023.03.003",
    line: t(
      "Using head motion frequencies, a classifier distinguished among head impacts in football, car crashes, and mixed martial arts with a median accuracy of 96% across 3,262 impacts. Models built for each impact type estimated brain strain more accurately.",
      "分类器根据头部运动的频率区分美式橄榄球、车祸和综合格斗中的头部撞击，在 3,262 次撞击中的分类准确率中位数为 96%。按撞击类型分别建模后，脑应变估计更准确。",
    ),
    more: [arxiv("2104.09082")],
  },
  {
    year: "2022",
    title: t(
      "Piecewise multivariate linearity between kinematic features and cumulative strain damage measure (CSDM) across different types of head impacts",
      "不同类型头部撞击下运动学特征与累积应变损伤度量（CSDM）之间的分段多元线性关系",
    ),
    by: "X. Zhan, Y. Li, Y. Liu, …, D. B. Camarillo",
    venue: both("Annals of Biomedical Engineering"),
    cite: "50(11): 1596-1607",
    href: "https://doi.org/10.1007/s10439-022-03020-0",
    line: t(
      "No single linear model captures the relationship between head motion and brain strain across all head impacts. After we grouped 3,161 impacts by head motion, a separate linear model for each group gave more accurate estimates.",
      "单一线性模型无法描述所有头部撞击中头部运动与脑应变的关系。将 3,161 次撞击按头部运动方式分组，每组分别拟合线性模型后，脑应变估计更准确。",
    ),
    more: [arxiv("2108.03498")],
  },
  {
    year: "2021",
    title: t(
      "AI-based analysis of CT images for rapid triage of COVID-19 patients",
      "基于人工智能的 CT 影像分析，用于 COVID-19 患者快速分诊",
    ),
    by: "Q. Xu, X. Zhan, Z. Zhou, Y. Li, …, G. Lu",
    venue: both("npj Digital Medicine"),
    cite: "4: 75",
    home: true,
    more: [code("https://github.com/terryli710/COVID_19_Rapid_Triage_Risk_Predictor")],
    href: "https://doi.org/10.1038/s41746-021-00446-z",
    line: t(
      "Models that combine chest CT, admission records and lab results to flag which patients were likely to need intensive care, a ventilator, or not survive.",
      "这些模型结合胸部 CT、入院记录和化验结果，用来标出哪些患者可能需要重症监护、需要呼吸机，或者可能无法存活。",
    ),
    post: "covid-ct-triage",
  },
  {
    year: "2021",
    title: t(
      "The relationship between brain injury criteria and brain strain across different types of head impacts can be different",
      "脑损伤判据与脑应变的关系可能因头部撞击类型而异",
    ),
    by: "X. Zhan, Y. Li, Y. Liu, …, D. B. Camarillo",
    venue: both("Journal of the Royal Society Interface"),
    cite: "18(179): 20210260",
    href: "https://doi.org/10.1098/rsif.2021.0260",
    line: t(
      "We tested 18 brain injury criteria on five datasets. The same value of a criterion can mean a different brain strain in a car crash than in football, so a criterion should be used with care outside the type of impact it was made for.",
      "我们在五个数据集上检验了 18 种脑损伤判据。同一判据的相同数值，在车祸和美式橄榄球的头部撞击中可能对应不同的脑应变，因此将判据用于其他撞击类型时应谨慎。",
    ),
    more: [arxiv("2012.10006")],
  },
  {
    year: "2021",
    title: t(
      "Predictive factors of kinematics in traumatic brain injury from head impacts based on statistical interpretation",
      "基于统计解读的头部撞击所致创伤性脑损伤的运动学预测因素",
    ),
    by: "X. Zhan, Y. Li, Y. Liu, …, D. B. Camarillo",
    venue: both("Annals of Biomedical Engineering"),
    cite: "49(10): 2901-2913",
    href: "https://doi.org/10.1007/s10439-021-02813-z",
    line: t(
      "We compared measures of head rotation as predictors of brain strain in head impacts from football, mixed martial arts, car crashes, and lab tests. Angular acceleration was the best predictor for most impacts.",
      "我们比较了头部旋转的不同运动指标对脑应变的预测能力，数据来自美式橄榄球、综合格斗、车祸和实验室试验中的头部撞击。在大多数撞击中，角加速度的预测效果最好。",
    ),
    more: [arxiv("2102.05020")],
  },
];

// The next two lists are on the research page and the CV page.
export const morePapers: Paper[] = [
  {
    year: "2025",
    title: t(
      "Brain tumor segmentation using deep learning: high performance with minimized MRI data",
      "用深度学习分割脑肿瘤：减少 MRI 序列仍保持高性能",
    ),
    by: "J. Huang, B. Yagmurlu, …, Y. Li, M. Iv, H. Itakura",
    venue: both("Frontiers in Radiology"),
    cite: "5: 1616293",
    href: "https://doi.org/10.3389/fradi.2025.1616293",
  },
  {
    year: "2025",
    title: t(
      "Physician-level classification performance across multiple imaging domains with a diagnostic medical foundation model and a large dataset of annotated medical images",
      "基于医学诊断基础模型和大规模标注影像数据集，在多个影像领域达到医生水平的分类表现",
    ),
    by: "A. H. Thieme, T. Miri, A. R. Marra, T. Kobayashi, G. Rodriguez-Nava, Y. Li, …, O. Gevaert",
    venue: t("medRxiv preprint", "medRxiv 预印本"),
    cite: "2025.05.30.25328646",
    href: "https://www.medrxiv.org/content/10.1101/2025.05.30.25328646v1",
  },
  {
    year: "2021",
    title: t(
      "Time window of head impact kinematics measurement for calculation of brain strain and strain rate in American football",
      "美式橄榄球中计算脑应变与应变率所需的头部撞击运动学测量时间窗",
    ),
    by: "Y. Liu, A. G. Domel, …, X. Zhan, Y. Li, …, D. B. Camarillo",
    venue: both("Annals of Biomedical Engineering"),
    cite: "49(10): 2791-2804",
    href: "https://doi.org/10.1007/s10439-021-02821-z",
  },
  {
    year: "2021",
    title: t(
      "Photosynthesis and related physiological parameters differences affected the isoprene emission rate among 10 typical tree species in subtropical metropolises",
      "光合作用及相关生理参数的差异影响亚热带大城市 10 种典型树种的异戊二烯排放速率",
    ),
    by: "J. Lyu, F. Xiong, N. Sun, Y. Li, C. Liu, S. Yin",
    venue: both("International Journal of Environmental Research and Public Health"),
    cite: "18(3): 954",
    href: "https://doi.org/10.3390/ijerph18030954",
  },
];

export const abstracts: Paper[] = [
  {
    year: "2023",
    title: t(
      "A deep learning-based multi-contrast MRI registration model with a realistic flow field and reduced over-smoothing effect",
      "基于深度学习的多对比度 MRI 配准模型：形变场更真实，过度平滑更少",
    ),
    by: "Y. Li, R. Chamberlain",
    venue: both("ISMRM 2023"),
    cite: "no. 4343",
    href: "https://archive.ismrm.org/2023/4343.html",
  },
  {
    year: "2022",
    title: t(
      "Detection of misalignments between multi-contrast brain MR datasets using deep learning",
      "用深度学习检测多对比度脑部 MR 数据之间的错配",
    ),
    by: "Y. Li, B. Duffy, K. Datta",
    venue: both("ASNR 2022"),
    cite: "no. 1455",
    href: "https://www.asnr.org/wp-content/uploads/2024/09/ASNR22-Proceedings_09.17.24.pdf#page=260",
  },
  {
    year: "2022",
    title: t(
      "QC of image registration using a DL network trained using only synthetic images",
      "仅用合成图像训练的深度学习网络实现图像配准质量控制",
    ),
    by: "Y. Li",
    venue: both("ISMRM 2022"),
    cite: "no. 1880",
    href: "https://archive.ismrm.org/2022/1880.html",
  },
];

export const talks: Paper[] = [
  {
    year: "2026",
    title: t("AI for Biomedicine", "生物医学中的人工智能"),
    venue: t("OpenRefinery, video", "OpenRefinery 录像"),
    href: "https://www.youtube.com/watch?v=Kz_LV64xKjE",
    post: "research-workflow-with-ai",
  },
];

export const role = t(
  "Research Scientist, AI, at Stanford University School of Medicine.",
  "斯坦福大学医学院，人工智能研究科学家。",
);

interface Row {
  when: L;
  what: L;
  where?: L;
  /** What was done there, one line each. */
  do?: L[];
  go?: { label: L; href: string }[];
}

export const jobs: Row[] = [
  {
    when: t("2023.09 - Now", "2023.09 - 至今"),
    what: t("Research Scientist, AI", "人工智能研究科学家"),
    where: t("Stanford Medicine, Gevaert Lab, Computational Medicine", "斯坦福医学院，计算医学部 Gevaert 实验室"),
    do: [
      t(
        "Developing a foundation model for lung lesions on chest CT (manuscript in preparation).",
        "正在开发用于胸部 CT 肺部病灶的基础模型（论文准备中）。",
      ),
      t(
        "Tested ten published chest X-ray models on 12 datasets from six countries, including previously unpublished hospital data.",
        "在来自六个国家的 12 个数据集上测试了 10 个已发表的胸片模型，数据集包括此前未公开的医院数据。",
      ),
      t(
        "Pre-trained glaucoma models using a clinical measure of the optic disc and tested them on six independent cohorts.",
        "以一项视盘临床测量指标预训练青光眼模型，并在六个独立队列中测试。",
      ),
      t(
        "Compared models that predict lung cancer mutations and stage from 3D CT.",
        "比较了基于三维 CT 预测肺癌基因突变和分期的模型。",
      ),
    ],
  },
  {
    when: both("2021.08 - 2023.08"),
    what: t("Deep Learning Research Scientist", "深度学习研究科学家"),
    where: t("Subtle Medical, Menlo Park, CA", "Subtle Medical，加州门洛帕克"),
    do: [
      t(
        "Ported SynthMorph to PyTorch for 3D MRI registration and added loss functions to encourage realistic deformations (ISMRM 2023).",
        "将三维 MRI 配准模型 SynthMorph 移植到 PyTorch，并加入约束形变的损失函数，使形变更符合实际（ISMRM 2023）。",
      ),
      t(
        "Trained a registration quality control network solely on synthetic images to detect misaligned scans (ISMRM, ASNR and RSNA 2022).",
        "仅用合成影像训练配准质控网络，以识别未对齐的扫描影像（ISMRM、ASNR 和 RSNA 2022）。",
      ),
      t(
        "Used self-supervised keypoint detection to check which body regions a scan covers.",
        "用自监督关键点检测检查扫描覆盖的解剖部位。",
      ),
    ],
  },
  {
    when: both("2020.09 - 2021.06"),
    what: t("Research Assistant", "助理研究员"),
    where: t("Stanford AIMI, Chaudhari Lab", "斯坦福 AIMI 中心，Chaudhari 实验室"),
    do: [
      t(
        "Worked with Akshay Chaudhari on a U-Net for vertebral segmentation on sagittal CT.",
        "在 Akshay Chaudhari 教授指导下，用 U-Net 分割矢状位 CT 上的椎体。",
      ),
    ],
  },
  {
    when: both("2020.06 - 2021.06"),
    what: t("Research Assistant", "助理研究员"),
    where: t("Stanford University, Gevaert Lab", "斯坦福大学，Gevaert 实验室"),
    do: [
      t(
        "Developed a COVID-19 triage model using CT, clinical records and lab results from 1,662 patients and tested it on 700 patients from other hospitals. Also developed a 3D model that learns lung lesion shape and worked on pre-training across pathology, CT and health records.",
        "结合 CT、临床记录和检验结果，基于 1,662 名患者的数据开发新冠分诊模型，并在其他医院的 700 名患者中测试。另开发了学习肺部病灶形态的三维模型，并开展了涵盖病理、CT 和电子病历的预训练。",
      ),
    ],
  },
  {
    when: both("2020.01 - 2021.06"),
    what: t("Research Assistant", "助理研究员"),
    where: t("Stanford University, Camarillo Lab, Bioengineering", "斯坦福大学生物工程系，Camarillo 实验室"),
    do: [
      t(
        "Worked with David Camarillo on machine learning for head impacts and brain strain, which led to five papers.",
        "跟随 David Camarillo 教授，用机器学习研究头部撞击与脑应变，共五篇论文。",
      ),
    ],
  },
];

export const schools: Row[] = [
  {
    when: both("2019.09 - 2021.06"),
    what: t("M.Sc. Biomedical Informatics", "生物医学信息学 理学硕士"),
    where: t("Stanford University", "斯坦福大学"),
  },
  {
    when: both("2018.01 - 2018.05"),
    what: t("International exchange program", "国际交流项目"),
    where: t("University of California, Berkeley", "加州大学伯克利分校"),
  },
  {
    when: both("2015.09 - 2019.06"),
    what: t("B.Sc. Resource and Environmental Science", "资源与环境科学 理学学士"),
    where: t("Shanghai Jiao Tong University", "上海交通大学"),
  },
];

export const openSource: Row[] = [
  {
    when: t("2023 - Now", "2023 - 至今"),
    what: both("Task Card"),
    do: [
      t(
        "Obsidian plugin for managing tasks, 4,000+ downloads.",
        "Obsidian 任务管理插件，4,000+ 次下载。",
      ),
    ],
    go: [code("https://github.com/terryli710/Obsidian-TaskCard")],
  },
  {
    when: both("2026"),
    what: both("Terminal-Bench-Science"),
    do: [
      t("We contributed two tasks to this benchmark.", "我们为这个基准测试贡献了两道题。"),
    ],
    go: [
      { label: both("lung-nodule-followup"), href: "https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/life-sciences/medicine/lung-nodule-followup" },
      { label: both("lung-methylation-silencing"), href: "https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/life-sciences/biology/lung-methylation-silencing" },
    ],
  },
  {
    when: both("2021"),
    what: t("COVID-19 triage", "新冠分诊模型"),
    do: [
      t(
        "Code for the COVID-19 triage model, written with the paper’s co-authors.",
        "与论文合作者共同编写的新冠分诊模型代码。",
      ),
    ],
    go: [code("https://github.com/terryli710/COVID_19_Rapid_Triage_Risk_Predictor")],
  },
];

export const teaching: Row[] = [
  {
    when: both("2026.09"),
    what: t("AI for Biomedicine", "生物医学中的人工智能"),
    where: t("Talk at OpenRefinery", "OpenRefinery 讲座"),
    go: [{ label: t("Video", "录像"), href: "https://www.youtube.com/watch?v=Kz_LV64xKjE" }],
  },
  {
    when: t("Autumn 2024", "2024 秋"),
    what: t("Guest lecture on data fusion in medical imaging", "客座讲课：医学影像中的数据融合"),
    where: t("Stanford University, Machine Learning Approaches for Data Fusion in Biomedicine (BIOMEDIN 221)", "斯坦福大学，Machine Learning Approaches for Data Fusion in Biomedicine（BIOMEDIN 221）"),
  },
];

export const review = {
  when: both("2025 - 2026"),
  text: t(
    "Reviewed 36 manuscripts for 19 journals, including Scientific Reports, BMC Medical Imaging, BMC Medical Informatics and Decision Making, Computer Methods and Programs in Biomedicine, and npj Cardiovascular Health.",
    "为 19 种期刊审阅了 36 篇稿件，期刊包括 Scientific Reports、BMC Medical Imaging、BMC Medical Informatics and Decision Making、Computer Methods and Programs in Biomedicine 和 npj Cardiovascular Health。",
  ),
};

export const skills: { what: L; list: L }[] = [
  { what: t("Languages", "编程语言"), list: both("Python, C++, R, SQL, Bash") },
  { what: t("Tools", "工具"), list: both("PyTorch, PyTorch Lightning, MONAI, Hugging Face Transformers, scikit-learn, OpenCV, Docker, Slurm") },
  {
    what: t("Methods", "方法"),
    list: t(
      "Self-supervised learning, vision-language models, multimodal fusion, generative models (VAE, diffusion), 3D registration and segmentation, radiomics, survival analysis",
      "自监督学习、视觉语言模型、多模态融合、生成模型（VAE、扩散模型）、三维配准与分割、影像组学、生存分析",
    ),
  },
];
