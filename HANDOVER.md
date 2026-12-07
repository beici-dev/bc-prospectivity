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
