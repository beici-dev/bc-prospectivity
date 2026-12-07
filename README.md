# Mineral prospectivity from public geochemistry

Predicting porphyry-Cu occurrences in British Columbia from stream-sediment geochemistry.
Public data, reproducible, CPU only.

Two label definitions, both measured end to end:

| Label | Positives | Spatial CV AUC | Top-10% capture | **True-holdout lift** |
| --- | ---: | ---: | ---: | ---: |
| Within 2 km of an occurrence | 1,397 | 0.881 [0.851, 0.904] | 61.8% | **3.4x** |
| On a reach downstream of one, <=5 km | 3,370 | 0.888 [0.864, 0.909] | 56.7% | **3.2x** |

(Negatives in both rows exclude samples that drain a deposit, and are at least 10 km from any
occurrence. These are the canonical numbers, printed by `src/99_reproduce.py`.)

The catchment label is more defensible and scores slightly better in cross-validation, but the
prospective skill — measured by withholding every deposit — is unchanged. Refining the label fixed 18%
of positives without moving the number that matters.

**The honest headline is the holdout: about 3.3x lift over random, not the 6.3x a cross-validated
score suggests.**

## What is here

| | |
| --- | --- |
| Data | 65,008 RGS samples x 133 analytical columns (BCGS GeoFile 2020-08), 15,142 MINFILE occurrences (DataBC) |
| Features | 60 elements (one method per element, detection limits handled) + 26 geological log-ratios |
| Labels | within 2 km of an occurrence = positive, beyond 10 km = negative, buffer discarded |
| Validation | 1 deg x 1 deg spatial block CV, 5-fold GroupKFold |
| Model | HistGradientBoosting, class-balanced |
| Geology context | stratigraphic unit adds +0.005 AUC (+2.7pp capture) |

## Six deposit families

| Family | n | AUC | top-10% capture | strict-subset AUC |
| --- | ---: | ---: | ---: | ---: |
| Porphyry Cu | 1,813 | 0.879 | 63.0% | 0.858 |
| Orogenic Au | 1,029 | 0.818 | 45.4% | 0.862 |
| VMS | 352 | 0.779 | 40.8% | 0.707 |
| Skarn | 612 | 0.766 | 41.9% | 0.834 |
| Epithermal Au-Ag | 421 | 0.761 | 44.3% | 0.746 |
| Magmatic Ni-Cu-PGE | 144 | 0.619 | 25.4% | 0.562 |

Magmatic Ni-Cu fails at chance level. That is not a tuning problem: stream-sediment samples integrate
catchments of tens of km2, while these sulphide bodies are tens to hundreds of metres across. The signal
is diluted before it ever reaches the sample.

## Four methodological findings

1. **Spatial CV matters most.** Random splits inflate AUC by **+0.046**.
2. **Detection-limit handling is model-dependent.** Trees: -0.001. Logistic regression: -0.031.
   Trees only care about rank, so replacing a constant with another constant changes nothing.
3. **Hand-crafted geological ratios barely help trees** (+0.003). GBDTs learn the interaction themselves.
4. **Strict labels cannot train, but must be reported.** Training on 117 strict positives gives 0.695;
   training on loose labels and evaluating on strict deposits gives 0.858.

Ranked by effect size: label definition (-0.184) > cross-region transfer (-0.11 to -0.055) > CV scheme (+0.046) >
block size (-0.049) > distance thresholds (-0.092) > geology features (+0.005) > model choice (-0.008)
> hand-crafted ratios (+0.003) > detection-limit handling (0.000 for trees). **How you define and
validate the task matters more than what you add or which model you use.**

Transfer check: training on the southern half and predicting the northern half gives AUC 0.821;
the reverse gives 0.766. A plain logistic regression matches the gradient-boosted tree (0.868 vs 0.876),
so the signal is in the data and the evaluation, not the algorithm.

---

## 中文说明

# 矿产预测：BC 省水系沉积物化探 → 矿床出现概率

用公开的地球化学数据预测矿床位置。纯 CPU 可复现。

**主要结果：斑岩铜 AUC 0.879，圈定 10% 面积覆盖 63% 的已知矿床。**

## 快速开始

```powershell
pip install -r requirements.txt

# 1. 下载数据（约 60 MB）
python src/00_download.py

# 2. 转换 xlsx 为 parquet（约 1 分钟）
python src/00b_convert.py

# 3. 依次运行
python src/01_profile.py        # 数据体检：覆盖率、未检出率
python src/02_labels.py         # 计算样点到矿床的距离
python src/03_features.py       # 特征矩阵：元素 + 地质比值
python src/04_baseline.py       # 基线模型
python src/05_ablation.py       # 2x2 消融
python src/06_linear_check.py   # 线性模型对照
python src/07_ratio_label.py    # 比值 × 标签 对照
python src/08_transfer.py       # 宽松训练 → 严格评估
python src/09_drop_test.py      # 特征剔除实验
python src/10_families.py       # 六类矿床
python src/11_map.py            # 成矿预测图
python src/12_capture_curve.py  # 捕获曲线
python src/13_geology.py        # 地质背景特征
python src/14_sensitivity.py    # 敏感性分析
python src/15_transfer_models.py # 区域迁移 + 模型对比
```

## 数据

| 数据 | 来源 | 规模 |
| --- | --- | --- |
| 区域化探 RGS | [BCGS GeoFile 2020-08](https://cmscontent.nrs.gov.bc.ca/geoscience/PublicationCatalogue/GeoFile/BCGS_GF2020-08.zip) | 65,008 样 × 193 列 |
| 矿床数据库 MINFILE | [DataBC](https://catalogue.data.gov.bc.ca/dataset/minfile-mineral-occurrence-database) | 15,142 处 |
| 全国化探（对照） | [USGS OFR 2004-1001](https://mrdata.usgs.gov/ngs/) | 74,408 点 |

## 结果

### 斑岩铜（L01–L04）

| 指标 | 数值 |
| --- | --- |
| AUC（空间分块 CV） | 0.879 |
| 圈定 5% 面积捕获 | 48.8% |
| 圈定 10% 面积捕获 | 63.0% |
| 圈定 20% 面积捕获 | 77.0% |
| 严格矿床子集 AUC | 0.858 |

![预测图](figures/map_prospectivity.png)
![捕获曲线](figures/capture_curve.png)
![特征重要性与效果排序](figures/importance_and_effects.png)

![候选靶区](figures/prospective_targets.png)

> The candidate areas cluster along known belts and scores decay with distance from known
> occurrences. The model interpolates within known belts; it does not discover new ones.

### 六类矿床

| 类型 | 矿床数 | AUC | 10%捕获 | 严格子集 AUC |
| --- | ---: | ---: | ---: | ---: |
| 斑岩铜 | 1,813 | 0.879 | 63.0% | 0.858 |
| 造山型金 | 1,029 | 0.818 | 45.4% | 0.862 |
| VMS | 352 | 0.779 | 40.8% | 0.707 |
| 矽卡岩 | 612 | 0.766 | 41.9% | 0.834 |
| 浅成低温金银 | 421 | 0.761 | 44.3% | 0.746 |
| 岩浆型镍铜 | 144 | 0.619 | 25.4% | 0.562 |

## 四个方法学结论

1. **空间分块交叉验证**是必须的。随机划分虚高 **+0.040 AUC**。
2. **未检出处理的代价是模型相关的**：树模型 −0.001，逻辑回归 −0.031。
3. **手工地质比值对树模型无效**（+0.003），价值在可解释性和线性模型。
4. **严格标签不能用来训练**（117 个正样本 → 0.695），但必须用来报告（宽松训练 → 严格评估 0.858）。

**A reusable checklist of eight self-checks for spatial prediction is in
[PROTOCOL.md](PROTOCOL.md)** — each item carries the measured cost of skipping it.

### Compared with the standard tool

[`GispoCoding/eis_toolkit`](https://github.com/GispoCoding/eis_toolkit) is the open-source library
behind the EIS QGIS plugin and the most complete implementation of this workflow. It covers more
ground than this repository — Weights of Evidence, fuzzy overlay, P-A curves — but all four of its
validation options (`split`, `kfold_cv`, `skfold_cv`, `loo_cv`) are non-spatial, and the default is a
random `train_test_split`.

On the same data that is worth **0.931 versus 0.881 AUC**, and roughly a factor of two in apparent
prospective skill. The audit, with a suggested twenty-line change, is in
[AUDIT-eis-toolkit.md](AUDIT-eis-toolkit.md).

Full details in [RESULTS.md](RESULTS.md). Write-ups:

- [article-en.md](article-en.md) - English, the four traps and the Ni-Cu failure
- [article-prospectivity.md](article-prospectivity.md) - Chinese

## 已知缺陷

1. 水系沉积物代表汇水盆地，不是一个点。距离阈值只是粗略替代。汇水盆地的实现已经写好并自检通过
   （`src/27_catchment.py`，含 Y 形河网、汇流、环路的单元测试），但没有在真实数据上跑过——
   HydroRIVERS 数据从这台机器上反复下载中断。
2. 湖泊沉积物（9,180 个）与河流沉积物混用。
3. 空间块只有 115 个，1°×1° 的块内仍可能有相关性。
4. 未使用地质图信息（`STRAT` 字段可用但未用）。
5. 岩浆型镍铜最弱（AUC 0.619，六类最低）。之前记录的 0.529 是配置不一致的产物，已修正。
6. 同区域 AUC 0.876，但跨区域迁移只有 0.77–0.82。前者是拟合能力，后者才是泛化能力。
7. 结论对块大小和距离阈值敏感（AUC 0.824–0.925），单点结果应给出区间。
