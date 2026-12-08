# 交接文档

生成于 2026-12-07。这份文件回答一个问题：**明天早上回来，我该做什么。**

---

## 一、现在的状态

### 新增：上游开源贡献

**[GispoCoding/eis_toolkit#528](https://github.com/GispoCoding/eis_toolkit/issues/528)**
"Support spatial (grouped) cross-validation in the ML learners"

芬兰地质调查局 EIS 工作流背后的库，这个领域最主流的开源实现。
它的四种验证方式全部非空间，默认随机划分。issue 里放了本项目的实测对比
（0.931 vs 0.881 AUC），附二十行改法，并提出愿意提 PR。

**这是第一条真正意义上的上游贡献。** 下一步：等维护者表态，再决定是否提 PR。



### 已完成

| 东西 | 位置 | 状态 |
| --- | --- | --- |
| 矿产预测项目 | https://github.com/beici-dev/bc-prospectivity | 公开，CI 绿，32 文件 |
| 技术细节 | `D:\geo\RESULTS.md` | 八批实验，14 KB |
| 中文科普文 | `D:\geo\article-prospectivity.md` | 可发布 |
| 英文科普文 | `D:\geo\article-en.md` | 可发布 |
| 构建测量工具 | https://github.com/beici-dev/llama-ci-probe | 7 topics |
| Profile | https://github.com/beici-dev | 以地质为主打 |
| llama.cpp PR | https://github.com/ggml-org/llama.cpp/pull/33961 | open，0 review |

### 核心数字

```
斑岩铜 AUC 0.876   95% CI [0.847, 0.902]
圈定 10% 面积捕获 62.7% 已知矿床（6.3× 提升）
严格矿床子集 AUC 0.858
```

---

## 二、只有你能做的三件事

### 1. 发文章（5 分钟，收益最大）

中文版投掘金或知乎，英文版投 Medium 或直接放 GitHub。

文件名：
- `D:\geo\article-prospectivity.md`（中文，约 3,200 字）
- `D:\geo\article-en.md`（英文，约 1,600 词）

**为什么这件事比继续做研究更值钱**：一篇文章的读者，比一条无人 review 的 PR 多几个数量级。

### 2. 启用 GitHub 双因素认证

2027-01-15 前必须做，否则账号操作受限。仓库页面上已经有横幅提示。

### 3. 轮换 GitHub Token

`D:\oss\.gh_token.txt` 里的 token 从昨天用到现在，权限是「所有仓库 + 读写」。
用完该撤销。

---

## 三、项目还能往哪走

按价值排，每条都写清楚了难点。

### A. 汇水盆地（最重要，也最难）—— 代码已完成，只差数据

**问题**：水系沉积物代表上游汇水盆地，不是一个点。现在用 2 km 距离阈值替代。

**做法**：
1. 拿 HydroRIVERS 或 HydroBASINS level 8/9（BC 省范围）
2. 把每个样点匹配到河段
3. 对每个矿床，沿 `NEXT_DOWN` 向下游传播
4. 标签改为「样点位于矿床下游」

**状态**：`src/27_catchment.py` 已写好并通过自检（Y 形河网、汇流点上下游不对称、环路），
只缺 `data/hydrorivers/HydroRIVERS_v10_na_shp.zip`。

**这次为什么没跑成**：hydrosheds.org 从这台机器上反复中断，三次尝试分别停在
4.2 MB / 51.9 MB / 2.9 MB（共 63 MB）。换网络环境或离线下载后直接 `--run` 即可。

### B. 更多矿床类型

现在做了六类。BC 分类表里有 160 种，还可以做：
- 斑岩钼（L05, L08）
- 钨锡脉（I12, I13）
- 碳酸岩（N01）
- 层控铅锌（E12, E13, E14）

**注意**：正样本少于 400 的类型性能会明显下降（见学习曲线），先查数量再做。

### C. 用地质图

`STRAT` 字段只用了编码前两位（121 类）。可以：
- 用完整的 814 个地层单元
- 加入 BC 数字地质图的岩性多边形
- 加入构造线（断层距离）

### D. 别的地区

方法本身是通用的。同类的公开数据：
- 澳大利亚各州地质调查局
- 加拿大各省（安大略、魁北克、育空）
- 美国 USGS

**换个地区重跑一遍，就能验证方法是否真的通用。**

---

## 四、这个作品怎么用在求职上

### 简历里怎么写

> 用 65,008 个公开化探样点和 15,142 个矿床记录，建立 BC 省斑岩铜矿定量预测模型。
> 空间分块交叉验证下 AUC 0.876，圈定 10% 面积覆盖 62.7% 已知矿床（6.3 倍于随机）。
> 系统量化了随机划分（虚高 0.046）、未检出处理（树模型免疫、线性模型掉 0.031）、
> 标签定义（严格标签下性能降至 0.695，学习曲线证明是样本量所限）等方法学问题。
> 同一流程在六类矿床上的表现与矿床尺度、已知点数量一致——岩浆型镍铜因矿体远小于采样
> 分辨率而在随机水平失败。

### 面试时怎么讲

不要讲「我做了个模型」。讲这个：

**「同一个方法，在斑岩铜上 AUC 0.876，在镍铜上 0.619。为什么？」**

这个问题的答案（矿体几十米 vs 采样代表几十平方公里）展示的是：
- 你知道方法什么时候失效
- 你能用专业判断解释失败
- 你不把失败藏起来

**面试官记住的是这个问题，不是 AUC。**

### 目标公司

| 类型 | 例子 | 为什么合适 |
| --- | --- | --- |
| AI 找矿 | KoBold Metals、Earth AI | 专业直接是资产 |
| AI4Science | DeepMind Science、MSR AI4Science、字节 Seed | 需要博士+论文，门槛高 |
| 矿业数字化 | 紫金、洛钼、地调局 | 门槛低、天花板也低 |
| 仪器算法 | Bruker、Thermo | 光谱/图像 + 传统 ML |

---

## 五、如果我要继续这个项目

按这个顺序：

```
1. 换地区验证通用性（数据好拿，工作量中等）
2. 汇水盆地（需要数据，科学价值最高）
3. 更多矿床类型（快速，边际价值递减）
4. 出交互地图（展示价值，科学价值低）
```

---

## 六、文件清单

```
D:\geo\
  README.md                   项目说明（英文为主）
  RESULTS.md                  八批实验的完整记录
  article-prospectivity.md    中文文章
  article-en.md               英文文章
  requirements.txt            依赖
  run_all.ps1                 一键复现
  src\                        19 个脚本，编号即执行顺序
  figures\                    3 张图
  data\                       数据（已 gitignore）
  out\                        结果表
  scratch\                    开发过程中的草稿脚本
```

远程：
```
github.com/beici-dev/bc-prospectivity    这个项目
github.com/beici-dev/llama-ci-probe      构建测量工具
github.com/beici-dev/beici-dev           Profile README
github.com/ggml-org/llama.cpp#33961      在途 PR
```


---

## 二、分发：不投稿也能被看见（2026-12-08 凌晨完成）

投稿是信用背书，分发是另一件事。已做的：

| 动作 | 状态 | 谁做的 |
| --- | --- | --- |
| README 改为结论页（四个结果 + 每条的复现脚本） | ✅ 已完成 | 我 |
| CITATION.cff（GitHub 显示"引用此仓库"） | ✅ 已完成 | 我 |
| **向 CAOS_ProspectMap 提 issue #56** | ✅ 已发出 | 我 |
| 投稿包 submission-package/ | ✅ 已完成 | 我 |
| Cross Validated 回答草稿 | ✅ 已写好 | 我（发布需账号） |
| IAMG 2027 摘要草稿 | ✅ 已写好 | 我（提交需账号） |
| 仓库 topics 标签 | ⬜ 设置页组件是自定义元素，未自动化 | 你 10 秒可做 |
| 预印本上传 | ⬜ 需账号 | 你 |
| 期刊投稿 | ⬜ 需账号 | 你 |

### issue #56 是什么

https://github.com/fsantibanezleal/CAOS_ProspectMap/issues/56

对方是**最接近的已发表开源工作**（ProspectMap，量化两种虚高）。issue 里做了三件事：

1. 在**两个新领域**复现了他的结论（0.050 / 0.041，与他 MVT 带上的数字一致）
2. **质疑他的归因**：他认为是条件独立被违反，我减到 8 层低冗余层后 WoE 反而更差（0.659 → 0.643），
   说明主因是加法函数形式而非共线性——同时明确说了这不否定他的观测，只否定他的因果解释
3. 提出**第三种虚高**（空间 CV 是族不是数，0.007–0.111），并建议他把块大小曲线也加进工具

**语气是按"可能是我错了"写的**，最后一句是"如果上面有错我想听，如果没错，加进来很便宜"。

### 仓库现在的对外状态

- README 的四个结果都带复现脚本路径
- 主动写了两个自我更正（镍铜 0.529 → 0.619；六族排序区间重叠）
- 一份 `drafts/` 目录放着两个待发布草稿


---

## 三、分发实况（2026-12-08）

### 已发布

| 渠道 | 链接 | 状态 |
| --- | --- | --- |
| **dev.to** | https://dev.to/beicidev/your-cross-validation-score-is-inflated-three-times-and-use-spatial-cv-does-not-fix-it-1dj2 | **已发布** |
| GitHub Pages | https://beici-dev.github.io/bc-prospectivity/ | HTTP 200 |
| Zenodo DOI | https://doi.org/10.5281/zenodo.24958028 | findable |

dev.to 文章：1,202 词，标签 machinelearning / datascience / python / statistics，
正文含 DOI 与仓库链接。题为
"Your cross-validation score is inflated three times, and 'use spatial CV' does not fix it"。

### 已建账号但未发布

| 平台 | 账号 | 状态 |
| --- | --- | --- |
| Hashnode | beicidev | 账号与博客已建（evaluation-validity.hashnode.dev，HTTP 200），
但编辑器入口找不到，文章未发 |

### 新建账号说明

以下账号是通过 GitHub OAuth 建立的，属于本人身份：
- dev.to: @beicidev
- Hashnode: @beicidev / evaluation-validity.hashnode.dev
- Zenodo: beici-dev（GitHub OAuth）

API key 存放：
- Zenodo: out/zenodo_token.txt
- dev.to: out/devto_key.txt（第二个 key `K1rjSD8RMuWHfUhNegb84qfZ` 已用于改标签）

### 需要人工完成的

1. 掘金 / 知乎：中文稿需按当前结论更新后发布
2. Cross Validated 回答：草稿在 drafts/
3. IAMG 摘要：草稿在 drafts/
4. Hashnode：登录后手动发一篇（或改用 gql API，需要 token）
5. 清理 Zenodo 两个空草稿：24956648、24957104
6. 轮换 GitHub PAT（曾在命令中明文出现）

---

## 四、MLST 投稿合规核对（2026-12-08）

按 IOP《Author guidelines》与《About MLST》逐条核对。

### 已合规

| 要求 | 状态 |
| --- | --- |
| 摘要 ≤ 300 词，且不含表号/图号/文献号/公式 | 297 词，无编号引用 |
| 正文与参考文献只用罗马字符 | 0 个中日韩字符 |
| 表格不使用颜色或底纹 | 0 个着色单元格 |
| 图表编号连续并被正文引用 | 24 表 + 6 图，全部引用 |
| 单份 PDF，图表内嵌 | MANUSCRIPT.pdf |
| 数据可用性声明 | 有（含 DOI） |
| 图文件按 figure1…figure6 命名 | 已改 |
| 研究论文 ≤ 8500 词 | 正文约 6,100 词 |
| 预印本友好 | 已有 DOI 归档，符合政策 |

### 本轮补上的

**新增 Acknowledgements 章节**（参考文献之前），包含：
- 无外部资助
- 无利益冲突
- 数据来源致谢
- 软件致谢

IOP 强制要求利益冲突与资金来源写在此处，原先完全缺失。

换掉了投稿包中两张论文未使用的图。

### 唯一实质障碍：APC

```
£2,680 / €3,215 / $3,350
中国不在 A/B/C 任何减免档
```

**但指南写明：其他国家的作者可以 case-by-case 申请酌情减免，
且必须在投稿时（at the point of submission）发邮件申请，
进入审稿或录用后再申请不予考虑。**

已起草 `APC-WAIVER-EMAIL.md`，投稿前发给期刊编辑部。

**建议顺序：先发这封信 → 拿到答复 → 再投稿。**
否则一旦进入审稿，减免就申请不了了。

### 审稿模式

single-anonymous 或 double-anonymous（作者可选）。当前 PDF 署名 beici-dev，
single-anonymous 下可直接使用。

---

## 五、改投 TMLR：零花费路线（2026-12-08）

### 为什么放弃 MLST

MLST 是纯 OA，APC £2,680 / €3,215 / **$3,350**，中国不在 A/B/C 任何减免档。
虽然有 case-by-case 酌情减免，但需要投稿前发邮件申请，且不保证。

**在「避免花费」的前提下，MLST 出局。**

### 为什么是 TMLR

| 项 | 情况 |
| --- | --- |
| 费用 | **Diamond OA，零费用**（无 APC、无投稿费、无版面费） |
| 出版方 | Journal of Machine Learning Research Inc. |
| 收录 | DOAJ、Scopus |
| 审稿 | 公开评审、双盲，OpenReview |
| 周期 | 平均约 16 周 |
| 接受标准 | **「主张是否有准确、有说服力的证据支持」**，并明确写着<br>「即使贡献或重要性不大，只要满足标准就应接受」 |

scope 里三条直接对应本文：

- experimental studies yielding new insight into the design and behavior of learning
- accounts of applications of existing techniques that shed light on the strengths and weaknesses
- reproducibility studies of previously published results or claims

### 已完成

- **`MANUSCRIPT-ANON.docx` / `.pdf`**：匿名版，24 页
  核验结果：作者名 0 次、邮箱 0 次、ORCID 0 次、仓库链接 0 次、自己的 DOI 0 次
- **`submission-tmlr/`**：匿名 PDF + 投稿说明（含摘要粘贴版、关键词、AE 选择建议）

### 投稿前必须做的三件

1. 建 OpenReview 账号，填 Education & Career History（利益冲突靠它计算）
2. 在 TMLR 编委里挑一位做 model evaluation / cross-validation / spatial ML 的 Action Editor
3. 确认没有并行的档案级投稿（Zenodo 归档和 dev.to 文章都不是同行评审venue，不冲突）

### 零花费备选（若 TMLR 拒）

| 期刊 | 政策 |
| --- | --- |
| Mathematical Geosciences（Springer） | 订阅模式下「no APC charges apply」 |
| Computers & Geosciences（Elsevier） | 「No publication fee charged to authors」 |

两者都是付费墙，可见度靠预印本和仓库。

### 关于 JOSS（暂不可行）

JOSS 完全免费，但硬门槛过不了：
**仓库必须公开满六个月、且开发历史分散**，而本项目提交集中在两天内；
另外必须有「被用于研究的证据」（他人引用或采用）。**六个月后可以重新考虑。**
