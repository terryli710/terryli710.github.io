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
  post: t("Post", "文章"),
  more: t("More papers and abstracts", "其他论文和会议摘要"),
  talks: t("Talks", "讲座"),
  resume: t("Résumé (PDF)", "简历（PDF）"),
  experience: t("Experience", "经历"),
  education: t("Education", "教育"),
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
    img: t("lineage-en", "lineage-zh"),
    home: true,
    name: t("Scholar Lineage", "学术世系"),
    line: t(
      "Given a scholar’s name, the site draws their doctoral advisors and earlier generations of advisors going back centuries. It uses data from Wikidata.",
      "输入学者姓名后，网站用 Wikidata 数据画出博士导师谱系，逐代向上追溯数百年。",
    ),
    go: open("https://scholar-lineage.pages.dev/", "https://scholar-lineage.pages.dev/?lang=zh"),
  },
  {
    img: both("lab"),
    home: true,
    name: both("lab-finder"),
    line: t(
      "The site maps 20 labs that published on your research question in the past year. It marks labs with active NIH grants.",
      "输入研究问题后，地图列出近一年发表相关论文的 20 家实验室，并标出仍获 NIH 资助的实验室。",
    ),
    go: open("https://lab-finder.pages.dev/"),
  },
  {
    // public/seeds/ is the output of its own project: change it there and copy it over.
    img: t("seeds-en", "seeds-zh"),
    night: true,
    name: t("With medical images, is AI too sure of itself?", "对于医学影像，AI 会不会过度“确信”？"),
    line: t(
      "This interactive page uses a CT scan of a box of sunflower seeds as an example. As the image gets noisier, five AI models try to find the emptiest seed and report how sure they are.",
      "这个互动页面以一盒瓜子的 CT 扫描图像为例。随着图像噪声增大，五个 AI 模型尝试找出最空的一颗瓜子，并给出各自的置信度。",
    ),
    go: open("/seeds/?lang=en", "/seeds/?lang=zh"),
  },
  // The next three are the output of their own projects too; AUTHORING.md says which.
  {
    img: t("xuanji-en", "xuanji-zh"),
    name: t("Xuanji Tu, a poem woven as a square", "璇玑图"),
    line: t(
      "The page shows how to read an old Chinese poem of 841 characters, woven as a square and said to be by Su Hui, who lived in the 4th century. You can then draw a thread across the characters to find other poems.",
      "璇玑图是一幅 841 字的方图，相传为四世纪的苏蕙所织，往不同方向读是不同的诗。网页先讲怎么读，之后可以自己拉线找诗。",
    ),
    go: open("/xuanji/?lang=en&tour=1", "/xuanji/?lang=zh"),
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
    img: t("tromso-en", "tromso-zh"),
    name: t("A window in Tromsø", "特罗姆瑟的窗"),
    line: t(
      "The page draws the view from a mountain above Tromsø, Norway, at this moment, using terrain, the positions of the sun and moon, and forecasts of the weather and northern lights. Drag sideways to change the time, up or down to change the date.",
      "挪威特罗姆瑟一座山上此刻的景色，由程序根据地形、日月位置、天气和极光预报画出。左右拖动改时间，上下拖动改日期。",
    ),
    go: open("/tromso-window/?lang=en", "/tromso-window/?lang=zh"),
  },
];

export interface Paper {
  year: string;
  title: L;
  venue: L;
  /** Left out when there is no public page. */
  href?: string;
  line?: L;
  /** A picture under public/img/cover/. */
  img?: string;
  /** The blog post about it, without -zh. */
  post?: string;
}

export const papers: Paper[] = [
  {
    // Title and numbers follow the second version of the preprint (24 October 2026).
    year: "2025",
    title: t(
      "Benchmarking classification tasks of chest X-ray AI across multinational public and private datasets",
      "基于多国公开与非公开数据集的胸部 X 线 AI 分类任务基准评估",
    ),
    venue: t("arXiv preprint, co-first author", "arXiv 预印本，共同第一作者"),
    href: "https://arxiv.org/abs/2505.16027",
    line: t(
      "We tested ten published chest X-ray classification models on 12 datasets from six countries. With sensitivity fixed at 95%, even the best models correctly classified only about a third of the exams without the finding as negative, and most models performed worse on hospital datasets than on public benchmarks.",
      "我们在来自六个国家的 12 个数据集上测试了 10 个已发表的胸片分类模型。灵敏度固定为 95% 时，即使表现最好的模型也只能将约三分之一实际无该征象的检查正确判为阴性，而大多数模型在医院数据集上的表现比在公开基准数据集上差。",
    ),
    post: "cxr-benchmark",
  },
  {
    year: "2025",
    title: t(
      "Supervised pre-training on intermediate phenotypes improves glaucoma detection",
      "以中间表型做有监督预训练，提升青光眼检测",
    ),
    venue: t("medRxiv preprint", "medRxiv 预印本"),
    href: "https://doi.org/10.1101/2025.04.22.25326210",
    line: t(
      "Pre-training on a clinically meaningful marker, the vertical cup-to-disc ratio, then transferring to six independent cohorts.",
      "用临床上有意义的中间指标（垂直杯盘比）做预训练，再迁移到六个独立队列。",
    ),
  },
  {
    year: "2024",
    title: t("A 3D lung lesion variational autoencoder", "三维肺部病灶变分自编码器"),
    venue: both("Cell Reports Methods"),
    href: "https://doi.org/10.1016/j.crmeth.2024.100695",
    line: t(
      "A 3D variational autoencoder learned lung lesion features from CT scans without outcome labels, and those features held up against radiomics for predicting clinical outcomes.",
      "一个 3D 变分自编码器在不使用结局标签的情况下，从 CT 影像中学到了肺部病灶的特征。在预测临床结局时，这些特征的表现和影像组学相当。",
    ),
    img: "lung-lesion-vae.jpg",
    post: "lung-lesion-vae",
  },
  {
    year: "2023",
    title: t("Multi-contrast MRI registration with a realistic flow field", "带真实形变场的多对比度 MRI 配准"),
    venue: both("ISMRM 2023"),
    href: "https://archive.ismrm.org/2023/4343.html",
    line: t(
      "SynthMorph ported to PyTorch, with Jacobian and cycle-consistency losses against unrealistic flow fields.",
      "把 SynthMorph 移植到 PyTorch，用雅可比与循环一致性损失抑制不真实的形变场。",
    ),
  },
  {
    year: "2021",
    title: t(
      "AI-based analysis of CT images for rapid triage of COVID-19 patients",
      "基于人工智能的 CT 影像分析，用于 COVID-19 患者快速分诊",
    ),
    venue: both("npj Digital Medicine"),
    href: "https://doi.org/10.1038/s41746-021-00446-z",
    line: t(
      "Models that combine chest CT, admission records and lab results to flag which patients were likely to need intensive care, a ventilator, or not survive.",
      "这些模型结合胸部 CT、入院记录和化验结果，用来标出哪些患者可能需要重症监护、需要呼吸机，或者可能无法存活。",
    ),
    img: "covid-ct-triage.jpg",
    post: "covid-ct-triage",
  },
];

// Only on the research page.
export const morePapers: Paper[] = [
  {
    year: "2023",
    title: t(
      "Machine-learning-based head impact subtyping based on the spectral densities of the measurable head kinematics",
      "基于可测头部运动学量的谱密度与机器学习的头部冲击亚型划分",
    ),
    venue: both("Journal of Sport and Health Science"),
    href: "https://doi.org/10.1016/j.jshs.2023.03.003",
  },
  {
    year: "2022",
    title: t(
      "Piecewise multivariate linearity between kinematic features and cumulative strain damage measure (CSDM) across different types of head impacts",
      "不同类型头部冲击下运动学特征与累积应变损伤度量（CSDM）之间的分段多元线性关系",
    ),
    venue: both("Annals of Biomedical Engineering"),
    href: "https://doi.org/10.1007/s10439-022-03020-0",
  },
  {
    year: "2022",
    title: t(
      "Deep learning quality control for multi-contrast brain MRI alignment",
      "多对比度脑 MRI 对齐的深度学习质量控制",
    ),
    venue: both("RSNA 2022"),
  },
  {
    year: "2022",
    title: t(
      "Detection of misalignments between multi-contrast brain MR datasets using deep learning",
      "用深度学习检测多对比度脑部 MR 数据之间的错配",
    ),
    venue: both("ASNR 2022"),
    href: "https://www.asnr.org/wp-content/uploads/2024/09/ASNR22-Proceedings_09.17.24.pdf#page=260",
  },
  {
    year: "2022",
    title: t(
      "QC of image registration using a DL network trained using only synthetic images",
      "仅用合成图像训练的深度学习网络实现图像配准质量控制",
    ),
    venue: both("ISMRM 2022"),
    href: "https://archive.ismrm.org/2022/1880.html",
  },
  {
    year: "2021",
    title: t(
      "The relationship between brain injury criteria and brain strain across different types of head impacts can be different",
      "脑损伤判据与脑应变的关系可能因头部冲击类型而异",
    ),
    venue: both("Journal of the Royal Society Interface"),
    href: "https://doi.org/10.1098/rsif.2021.0260",
  },
  {
    year: "2021",
    title: t(
      "Time window of head impact kinematics measurement for calculation of brain strain and strain rate in American football",
      "美式橄榄球中计算脑应变与应变率所需的头部冲击运动学测量时间窗",
    ),
    venue: both("Annals of Biomedical Engineering"),
    href: "https://doi.org/10.1007/s10439-021-02821-z",
  },
  {
    year: "2021",
    title: t(
      "Predictive factors of kinematics in traumatic brain injury from head impacts based on statistical interpretation",
      "基于统计解读的头部冲击所致创伤性脑损伤的运动学预测因素",
    ),
    venue: both("Annals of Biomedical Engineering"),
    href: "https://doi.org/10.1007/s10439-021-02813-z",
  },
];

export const talks: Paper[] = [
  {
    year: "2026",
    title: t("AI for Biomedicine", "生物医学中的人工智能"),
    venue: both("OpenRefinery"),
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
  where: L;
}

export const jobs: Row[] = [
  {
    when: t("2023.09 - Now", "2023.09 - 至今"),
    what: t("Research Scientist, AI", "人工智能研究科学家"),
    where: t("Stanford Medicine, Gevaert Lab, Computational Medicine", "斯坦福医学院，计算医学部 Gevaert 实验室"),
  },
  {
    when: both("2021.08 - 2023.08"),
    what: t("Deep Learning Research Scientist", "深度学习研究科学家"),
    where: t("Subtle Medical, Menlo Park, CA", "Subtle Medical，加州门洛帕克"),
  },
  {
    when: both("2020.01 - 2021.06"),
    what: t("Research Assistant", "助理研究员"),
    where: t(
      "Stanford University: Gevaert Lab, Camarillo Lab, AIMI",
      "斯坦福大学：Gevaert 实验室、Camarillo 实验室、AIMI 中心",
    ),
  },
];

export const schools: Row[] = [
  {
    when: both("2019.09 - 2021.06"),
    what: t("M.Sc. Biomedical Informatics", "生物医学信息学 理学硕士"),
    where: t("Stanford University", "斯坦福大学"),
  },
  {
    when: both("2015.09 - 2019.06"),
    what: t("B.Sc. Resource and Environmental Science", "资源与环境科学 理学学士"),
    where: t("Shanghai Jiao Tong University", "上海交通大学"),
  },
];
