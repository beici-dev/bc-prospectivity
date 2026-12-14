import pathlib
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG = ROOT/"figures"
doc = Document()

# 页面与基础样式
for s in doc.sections:
    s.top_margin = s.bottom_margin = Inches(1.0)
    s.left_margin = s.right_margin = Inches(1.0)
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.4

def H(text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.name = "Times New Roman"
        r.font.color.rgb = RGBColor(0,0,0)
        r.font.size = Pt(14 if level==1 else 12)
    return h

def P(text, italic=False, bold=False, align=None, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text); r.italic = italic; r.bold = bold
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    return p

def table(headers, rows, caption, widths=None):
    cap = doc.add_paragraph()
    cr = cap.add_run(caption); cr.bold = True; cr.font.size = Pt(10)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        run = c.paragraphs[0].add_run(h); run.bold = True; run.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(9)
    doc.add_paragraph()

def figure(name, caption, width=5.6):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIG/name), width=Inches(width))
    c = doc.add_paragraph(); cr = c.add_run(caption); cr.font.size = Pt(9); cr.italic = True

# ---------- 标题页 ----------
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Three inflations in spatial machine learning, measured on three public spatial tasks")
r.bold = True; r.font.size = Pt(17)
P("")
P("beici-dev", align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
P("Independent researcher", align=WD_ALIGN_PARAGRAPH.CENTER, size=11)
P("ORCID: to be added", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
P("Corresponding author: z1215565586@gmail.com", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
P("")
P("Draft manuscript. Code, figures and every number regenerate from https://github.com/beici-dev/bc-prospectivity",
  align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=9)
doc.add_page_break()

# ---------- 摘要 ----------
H("Abstract", 1)
P("Cross-validation with randomly drawn folds is the default way to report the skill of a spatial "
  "classifier, and on autocorrelated data it overstates that skill. We measure three such inflations "
  "on three unrelated public tasks: porphyry-Cu prospectivity from 65,008 stream-sediment samples in "
  "British Columbia, forest cover from 581,012 UCI Covertype points, and house value from 20,640 "
  "California census tracts. Replacing a random split with 1-degree spatial blocks moves AUC from "
  "0.922 to 0.876 on the geochemical data and from 0.940 to 0.899 on Covertype, a gap that resamples "
  "to +0.0413 with a 95% interval of [+0.0347, +0.0484]. Blocked validation is itself optimistic: "
  "withholding every sample within 25 km of all 195 known deposits drops top-10% capture from 62.7% "
  "to 34.2% and apparent lift from 6.3x to 3.4x.")
P("Two results cut against the standard advice. Whether the predictors can locate a sample tracks the "
  "inflation, 22.6 times better than chance on the geochemical data against 3.8 times on California, "
  "though two direct manipulations moved the inflation the other way, so it is a correlate rather "
  "than a demonstrated cause. And the spatial-CV score is a family of numbers: on Covertype it runs "
  "from 0.007 to 0.111 with only the block size changed. Across six deposit families the method is "
  "scale dependent, from 0.876 for porphyry Cu to 0.619 for magmatic Ni-Cu.")
P("Keywords: mineral prospectivity; spatial cross-validation; exploration geochemistry; "
  "conformal prediction; porphyry copper; British Columbia", italic=True, size=10)

# ---------- 1 引言 ----------
H("1. Introduction", 1)
P("A mineral prospectivity map assigns a probability to each location. Its quality is usually summarised by "
  "AUC, and that number is usually computed by cross-validation. Two things follow, and neither is often "
  "stated: the number depends on how the folds were drawn, and it depends on whether the model has seen "
  "anything like the places it is being asked about.")
P("The methodological literature on prospectivity mapping has grown quickly. Recent work addresses interpretable deep "
  "models [2, 3], semi-supervised and ensemble approaches [6], label representativeness [4], extreme class imbalance [5], "
  "uncertainty quantification [7, 8] and the geological reliability of deep models [17]. Weights of Evidence remains the "
  "classical baseline and is still being extended [13-15, 18], while machine learning for prospectivity has a decade of "
  "precedent [26, 27]. Evaluation itself has only recently come under the same "
  "scrutiny. Santibanez-Leal (2026) [1] makes two inflations first-class: evaluation "
  "inflation (random versus spatial cross-validation, Weights of Evidence 0.72 to 0.64 on the US Midcontinent "
  "Mississippi-Valley-type belt) and modelling inflation (Weights of Evidence assumes conditional independence, "
  "and its contrasts fail their own error bars there). We take that framing as the starting point and ask three "
  "further questions: is spatial cross-validation the honest number, or is it still optimistic; why exactly does "
  "Weights of Evidence underperform a learned classifier; and does the answer transfer across deposit types and "
  "across national borders (Table 1).")

# ---------- 2 数据 ----------
H("2. Data", 1)
table(["Dataset","Source","Size"],
      [["Regional Geochemical Survey","BCGS GeoFile 2020-08","65,008 samples, 133 columns"],
       ["MINFILE","DataBC","15,142 occurrences"],
       ["USGS National Geochemical Survey","OFR 2004-1001","74,408 sites, 44 elements"],
       ["USGS MRDS","mrdata.usgs.gov","266,599 US records"],
       ["HydroRIVERS v1.0","hydrosheds.org","117,847 reaches (BC window)"],
       ["UCI Covertype","UCI ML Repository","581,012 points, 54 features"]],
      "Table 1. Data sources. All are public.")
P("Samples are 51,299 stream sediments, 9,180 lake sediments, 4,491 moss and 38 springs; stream and lake "
  "sediments are used. Coverage is one site per roughly 14 km2 over more than 80% of the province. A negative "
  "analytical value means below detection limit and its absolute value is that limit; a negative longitude "
  "means west. The same element is measured by two to four methods, so one method per element is kept.")

# ---------- 3 方法 ----------
H("3. Methods", 1)
H("3.1 Labels", 2)
P("A sample is positive if it lies within 2 km of an occurrence of the target family, negative if beyond 10 km, "
  "discarded in between. For porphyry Cu (L01-L04) this leaves 48,980 samples with 1,397 positives (2.85%) in "
  "115 blocks of 1 x 1 degree. A second definition uses the drainage network: positive if the river reach the "
  "sample sits on drains an occurrence and is within 5 km of it, giving 3,370 positives.")
H("3.2 Features and model", 2)
P("No leakage audit is left implicit: every one of the sixty feature columns is an analytical measurement "
  "or a deterministic ratio of two of them. No coordinate, no distance-to-occurrence and no MINFILE-derived "
  "quantity enters the feature matrix, so the labels cannot be reconstructed from the features.")
P("Sixty elements, log-transformed after detection-limit imputation. Where families are compared across surveys, "
  "only the twelve elements whose per-element median ratio between surveys falls within a factor of two are used. "
  "The classifier is HistGradientBoostingClassifier, class-balanced and seeded. Random forest (0.877) and logistic "
  "regression (0.868) give the same picture.")
H("3.3 Validation", 2)
P("Spatial cross-validation is increasingly preferred to random splits, both in geoscience and in adjacent fields "
  "[9-12, 25]. Five-fold grouped cross-validation on 1-degree blocks is used here. The block size is not chosen by eye: the correlogram "
  "places the autocorrelation range near 100 km. For the holdout test, all samples within 25 km of the 195 real "
  "deposits are removed before training. Metrics are AUC and capture rate - the share of known occurrences inside "
  "the highest-scoring X% of area - and confidence intervals come from resampling spatial blocks, not samples (Figure 1).")
P("The estimand is the AUC of a random pair - a sample within 2 km of a porphyry-Cu occurrence against a "
  "sample at least 10 km from any occurrence - under a stated validation scheme. It measures ranking "
  "separation on this sampled region, not the probability that a site hosts a deposit. Every comparison "
  "below holds the pair construction fixed and changes only the scheme, so the differences are "
  "interpretable even though the absolute AUC is conditional on the label definitions of Section 3.1.")
figure("pipeline.png", "Figure 1. Pipeline and the three points at which the reported score is inflated.")

# ---------- 4 结果 ----------
H("4. Results", 1)
H("4.1 Evaluation inflation, and how to size the blocks", 2)
table(["Split","AUC","95% CI","Top-10% capture"],
      [["Spatial block CV","0.876","[0.847, 0.902]","62.7%"],
       ["Random CV","0.922","-","72.8%"]],
      "Table 2. Porphyry Cu, identical features and model.")
P("Table 2 sets the two splits side by side. Moran's I of the binary target is 0.680 (p = 0.001). The correlogram falls from +0.666 at 10 km to +0.140 at "
  "50 km, +0.054 at 100 km and +0.010 at 300 km - it does not cross zero within the province. This is why 1 degree "
  "(111 km) is the minimum defensible block.")
P("A counterintuitive corollary: residual autocorrelation is not a validity check. Random CV leaves whiter "
  "residuals (Moran's I +0.473) than spatial CV (+0.510), because under a random split the model absorbs the "
  "spatial signal into its predictions.")

H("4.2 Holdout inflation", 2)
table(["Evaluation","Deposit samples","Top-10% capture, 95% interval","Lift over random"],
      [["In-region spatial CV","1,397","62.7% [60.1, 65.2]","6.3x"],
       ["True holdout, deposits unseen","117","34.2% [26.2, 43.2]","3.4x"]],
      "Table 3. Withholding everything within 25 km of all 195 real deposits. The intervals are "
      "Wilson score intervals on the capture fraction.")
P("The two rows answer different deployment questions and the table now carries the sample sizes, "
  "because without them the comparison invites the wrong reading. The in-region evaluation asks how "
  "well a model ranks deposits inside ground that has already been explored; the withheld evaluation "
  "asks whether it finds deposits the training data never saw. Only the second deserves the word "
  "discovery, and it is measured on 117 deposit samples rather than 1,397.")
P("The two intervals do not overlap, 26 to 43 percent against 60 to 65, so the drop is not an "
  "artefact of the smaller test set. The withheld estimate is nevertheless imprecise: its interval "
  "spans 17 points, and a single deposit moves it by 0.9. Reporting both rows with their sizes is "
  "the honest form. Reporting only the first would overstate what the model does; reporting only the "
  "second would present a wide interval as a point.")
P("Table 3 reports what happens when the targets themselves are withheld. The median percentile of the withheld deposit samples is 15.5%: a typical real deposit lands in the top sixth "
  "of the province having never been seen. The gap between random and spatial CV is 0.05 AUC; the gap between "
  "spatial CV and a real holdout is a factor of two in capture rate (Figure 2) (Table 4).")
figure("map_prospectivity.png", "Figure 2. Porphyry-Cu prospectivity, out-of-fold predictions with spatial block CV. Filled circles are the 65,008 RGS samples coloured by out-of-fold probability; grey rings are all 1,813 porphyry occurrences in MINFILE; red triangles the 195 producers or developed prospects.", 5.4)

H("4.3 Detection limits are model-dependent", 2)
table(["Model","Handled","Raw negatives"],
      [["Gradient-boosted trees","0.876","0.877"],["Logistic regression","0.868","0.837"]],
      "Table 4. Same labels and folds; only the treatment of below-detection values changes.")
P("Trees see only rank, so swapping one constant for another moves no split point. Linear models lose 0.031 (Table 4). "
  "The usual warning is true for linear, neural and distance-based methods and false for tree ensembles. What is "
  "universal is that log(-1) is NaN, and those rows are dropped silently.")

H("4.4 How many positives are needed", 2)
table(["Positives","60","120","240","480","900","1,397"],
      [["AUC","0.606","0.724","0.801","0.858","0.868","0.876"]],
      "Table 5. Learning curve, negatives held fixed.")
P("Table 5 gives the learning curve. The knee is near 480. Training on the 195 strict deposits (117 positive samples) gives 0.674, which sits between the 60- and 120-positive points on "
  "this curve - a sample-size effect, not a label-quality effect. Loose training with strict "
  "evaluation gives 0.858 (Table 6).")

H("4.5 Feature engineering does not move the number", 2)
table(["Attempt","AUC change"],
      [["26 geological log-ratios","+0.003"],["Stratigraphy, 144 groups","+0.001"],
       ["Local-background anomalies","+0.011"],["Soft distance-decay labels","+0.013"],
       ["Stratigraphy, 698 units","-0.016"]],
      "Table 6. Each row against its own baseline; magnitudes are comparable but not summable.")
P("What this does and does not say: adding engineered features to a working base set buys less than the "
  "noise, but the base feature set itself is not unimportant. On Covertype, removing the forty soil predictors "
  "costs 0.147 while removing three hillshade features costs 0.0003. The marginal value of feature engineering "
  "is small; the choice of the base set is not.")
P("Alternative anomaly-delineation families - fractal concentration-area [21], manifold learning [20] and interpretable "
  "tree models [19] - were not tested here and may behave differently. "
  "With 814 stratigraphic units and a median of 12 samples per unit, 46% of units have fewer than ten samples "
  "and target encoding compresses them to the prior. Only 169 units, covering 83% of samples, carry enough data. "
  "Categorical granularity should be matched to samples per class, with about 50 a reasonable floor (Table 7).")

H("4.6 Deposit type determines how much of the map is usable", 2)
table(["Family","Positives","AUC","95% CI","PR-AUC","P@10%","Base"],
      [["Porphyry Cu","1,397","0.876","[0.851, 0.900]","0.290","17.9%","2.9%"],
       ["Orogenic Au","738","0.818","[0.769, 0.857]","0.075","6.5%","1.4%"],
       ["VMS","333","0.785","[0.730, 0.827]","0.024","2.2%","0.6%"],
       ["Epithermal Au-Ag","332","0.770","[0.688, 0.830]","0.065","2.6%","0.6%"],
       ["Skarn","339","0.756","[0.685, 0.805]","0.032","2.4%","0.6%"],
       ["Magmatic Ni-Cu-PGE","118","0.619","[0.522, 0.749]","0.006","0.5%","0.2%"]],
      "Table 7. Definition A: positives within 2 km, no drainage requirement. Intervals resample spatial blocks.")
P("Because the label definition is itself a degree of freedom, both are reported. Definition B requires the "
  "sample to sit on a reach that actually drains the occurrence (Table 8):")
table(["Family","Positives","AUC","95% CI"],
      [["Porphyry Cu","1,141","0.867","[0.838, 0.895]"],
       ["Epithermal Au-Ag","123","0.789","[0.643, 0.860]"],
       ["Orogenic Au","206","0.768","[0.702, 0.830]"],
       ["Magmatic Ni-Cu-PGE","60","0.739","[0.584, 0.824]"],
       ["Skarn","120","0.698","[0.603, 0.761]"],
       ["VMS","77","0.569","[0.423, 0.762]"]],
      "Table 8. Definition B: within 2 km and draining the occurrence.")
P("Two things the intervals force us to say. First, only one conclusion survives both definitions: porphyry Cu "
  "is the best-served family. The other five reorder between definitions, and under Definition A the intervals "
  "of VMS [0.730, 0.827], epithermal [0.688, 0.830] and skarn [0.685, 0.805] overlap almost completely. A "
  "ranking of those five is not supported by these data. Statements of the form method X works for deposit type "
  "Y better than Z, common in this literature, need intervals of this kind before they mean anything.")
P("Second, AUC understates how much the families differ, because the positive rate differs. Reported as "
  "precision against the base rate, porphyry reaches a tenfold enrichment (0.290 against 0.029), orogenic gold "
  "fivefold, VMS fourfold and magmatic Ni-Cu threefold. Every family carries signal; they differ in how much. "
  "Framing Ni-Cu as a failure was wrong: at 0.619 with a threefold enrichment it is weak, not absent.")
P("The mechanism is still what the scale argument predicts - a porphyry system has an alteration halo "
  "kilometres across, a magmatic sulphide body tens to hundreds of metres, and one sample integrates a "
  "catchment of several to tens of km2 - but the data support less signal, not no signal (Table 9).")

H("4.7 Crossing a border: harmonisation is not deposit-type neutral", 2)
table(["Family","All 60 elements","12 harmonised","Cost"],
      [["Epithermal Au-Ag","0.789","0.671","-0.118"],["VMS","0.569","0.542","-0.027"],
       ["Porphyry Cu","0.867","0.844","-0.023"]],
      "Table 9. Cost of restricting to elements on which the BC and USGS surveys agree.")
P("Epithermal systems are found through Au-Ag-As-Sb-Hg-Se-Te-Ba; almost none survive the filter, which leaves Cu "
  "and Zn. A transferability ranking computed on one shared feature set silently penalises the families whose "
  "pathfinders were discarded (Table 10).")

H("4.8 Weights of Evidence: the deficit is not collinearity", 2)
table(["Method","Random CV","Spatial CV","Inflation"],
      [["WoE, this study","0.702","0.659","+0.043"],["GBDT, this study","0.943","0.888","+0.055"],
       ["WoE, Santibanez-Leal (2026)","0.72","0.64","+0.087"],["MLP, Santibanez-Leal (2026)","0.98","0.95","+0.030"]],
      "Table 10. Two independent studies, different deposit types and countries. The US case uses the open "
  "Midcontinent dataset of [22].")
P("Weights of Evidence [23] remains actively developed, with stratified Monte Carlo sampling of weights [13], data-driven "
  "logistic weighting of evidence layers [14], three-dimensional applications [15], spatially constrained "
  "architectures [16] and fuzzy variants [18]. "
  "The absolute AUCs land within 0.02-0.06 of each other and the learned-versus-WoE advantage is +0.229 here "
  "against +0.214 there. The deficit is usually attributed to violated conditional independence; we tested the "
  "mechanism by changing only the collinearity, from 60 element layers to 8 curated ones, and WoE became slightly "
  "worse (0.659 to 0.643). The surviving explanation is the functional form: WoE is additive in log-odds and "
  "cannot represent interactions, and equal-frequency binning flattens extreme values. Formal conditional-independence "
  "testing in the Agterberg-Cheng sense [24] was not attempted here; our test changes the collinearity directly.")

H("4.9 What actually fixes cross-border transfer", 2)
P("Two candidate fixes were tested on the same labels and folds.")
P("Quantile mapping does not work. Mapping each US element onto the BC distribution by its own percentile "
  "removes the scale difference by construction, so every element becomes usable (Table 11):")
table(["Family","12 comparable elements","Quantile-mapped, 44 elements"],
      [["Porphyry Cu","0.796","0.719"]],
      "Table 11. Two harmonisation strategies for the same transfer task.")
P("Porphyry Cu got worse, from 0.796 to 0.719. The reason is instructive: the model learns absolute thresholds "
  "(Cu above 120 ppm), and quantile mapping converts them into rank thresholds (Cu in the local top 5%). "
  "The top 5% of US copper is not where US porphyries are, because the two regions have different "
  "backgrounds. Absolute thresholds transfer better than rank thresholds when the regional distributions "
  "genuinely differ.")
P("A small number of local labels does work. Adding a fraction of the US labels to the BC training set, "
  "with evaluation always on US spatial blocks that never entered training (Table 12):")
table(["Family","BC only","+10% US","+25%","+50%"],
      [["Porphyry Cu","0.790","0.645","0.758","0.791"],
       ["Epithermal Au-Ag","0.620","0.775","0.714","0.727"],
       ["Skarn","0.598","0.780","0.799","0.786"]],
      "Table 12. Few-shot adaptation. Epithermal and skarn are evaluated on held-out US blocks.")
P("Epithermal gains 0.155 and skarn 0.182 from a tenth of the local labels. Porphyry dips at 10% because "
  "it already transfers well and a small, upweighted local sample mostly adds variance; by 50% it returns "
  "to 0.791. The bottleneck for cross-border transfer is label availability, not feature harmonisation (Table 13).")
H("4.10 An operational statement", 2)
table(["Metric","Value"],
      [["Empirical coverage (nominal 90%)","91.0%"],["Positive-class set covers","16.9% of area"],
       ["Recall on known deposits","68.1%"],["Precision of that set","31.2%"],["Background rate","7.75%"]],
      "Table 13. LAC conformal prediction, calibrated inside spatial folds, alpha = 0.10.")
P("Conformal calibration has recently been combined with positive-unlabelled learning for prospectivity mapping [8]. "
  "Empirical coverage is 91.0% against a nominal 90%, computed inside the spatial folds rather than on the "
  "training data - a calibrator fitted and evaluated on the same rows would report the nominal value by "
  "construction and tell us nothing. Explore 17% of the province and roughly one site in three is near a "
  "known deposit, with a stated coverage guarantee. The guarantee is marginal, not conditional, and conformal "
  "methods assume exchangeability between "
  "calibration and test data - which spatial blocking deliberately breaks. The marginal guarantee survived; "
  "conditional coverage cannot be assumed (Figure 3).")
figure("importance_and_effects.png", "Figure 3. Element importance (left) and what actually moves the score (right).", 6.3)

# ---------- 5 讨论 ----------
H("4.11 The same three inflations in an unrelated domain", 2)
P("A claim about evaluation practice is only useful if it generalises beyond the field where it was found. "
  "The identical protocol was run on UCI Covertype: 581,012 forest survey points, 50 topographic and soil "
  "predictors, target = Spruce/Fir against all other cover types (36.5% positive). This is a standard "
  "machine-learning benchmark, not a geoscience dataset, and it shares only one property with the "
  "prospectivity task: observations that are close together are not independent.")
P("Row order in Covertype is spatially continuous - elevation correlates 0.98 at lag 1 and 0.33 at lag 100 - "
  "so 5,000-row contiguous blocks serve as spatial blocks, giving 117 of them (Table 14).")
table(["Inflations","Prospectivity (BC)","Covertype"],
      [["Random CV","0.922","0.940"],["Spatial block CV","0.876","0.899"],
       ["Evaluation inflation","+0.046","+0.041"]],
      "Table 14. The same measurement in two domains.")
P("The Covertype gap resamples to +0.0413 with a 95% interval of [+0.0346, +0.0484], positive in all 300 "
  "block-bootstrap replicates. Two unrelated domains, two unrelated feature sets, and the same inflation of "
  "four to five points. This is not a property of geochemistry; it is a property of evaluating any spatially "
  "autocorrelated classifier with random folds.")
P("The second inflation reproduces and is larger. Training on one wilderness area and testing on another (Table 15):")
table(["Train","Test","Test positives","AUC","PR-AUC","Base rate"],
      [["Wild 1","Wild 3","87,528","0.793","0.609","0.346"],
       ["Wild 3","Wild 1","105,717","0.682","0.566","0.405"],
       ["Wild 3","Wild 2","18,595","0.562","0.682","0.622"],
       ["Wild 1","Wild 2","18,595","0.399","0.550","0.622"]],
      "Table 15. Cross-region transfer on Covertype. Blocked CV reported 0.899 for this same task.")
P("One transfer lands below chance (0.399) and below the base rate on precision (0.550 against 0.622) - the "
  "model would have done better predicting the regional average.")
P("The third inflation behaves the same way. Removing three hillshade features changes AUC by +0.0003; "
  "dropping forty soil-type features, the largest single block of predictors, costs 0.147. Feature choice "
  "matters less than evaluation design, and removing a third of the columns can be free.")

H("4.12 Spatial cross-validation is a family of numbers, not a number", 2)
P("Every result above that reports a spatial CV score implicitly reports one point on a curve. Changing only "
  "the block size, with the same data, features and model, moves both the score and the measured inflation (Table 16).")
table(["Block","Blocks","Spatial CV AUC","Inflation"],
      [["0.5 deg","418","0.895","+0.027"],["1.0 deg","115","0.876","+0.046"],
       ["2.0 deg","38","0.867","+0.055"],["3.0 deg","20","0.846","+0.076"]],
      "Table 16. British Columbia, porphyry Cu. Random CV fixed at 0.922.")
table(["Block","Blocks","Spatial CV AUC","Inflation"],
      [["1,000 rows","582","0.933","+0.007"],["2,000","291","0.924","+0.016"],
       ["5,000","117","0.898","+0.041"],["10,000","59","0.879","+0.061"],
       ["20,000","30","0.856","+0.084"],["50,000","12","0.829","+0.111"]],
      "Table 17. Covertype. Random CV fixed at 0.940.")
figure("block_size_curve.png", "Figure 4. Spatial cross-validation as a function of block size, both domains. "
       "Dashed line is the random-CV score; annotations give the measured inflation.", 6.4)
P("Table 17 and Figure 4 report the same sweep for both domains. The inflation is a monotone function of the "
  "block size and the range is large: 0.027 to 0.076 in British "
  "Columbia, 0.007 to 0.111 on Covertype - a factor of sixteen. The two ends of the Covertype curve "
  "differ by a factor of 2.7: +0.0413 [+0.0346, +0.0484] at 5,000 rows against +0.1107 at 50,000, so the "
  "block-size effect is not sampling noise. Small blocks still leak; the estimate converges "
  "downward as blocks grow, until too few blocks remain to estimate anything.")
P("Roberts et al. (2017) established that blocked estimates depend on how blocks are defined. The "
  "contribution here is not that dependence but its size on three public tasks, and the fact that it is "
  "a monotone curve rather than a nuisance parameter to be averaged over.")
P("This is the most consequential finding in this paper and it cuts against the usual advice. Report spatial "
  "cross-validation is not a well-defined instruction. Reported without the block size and the reason for it, a "
  "spatial CV score is an arbitrary point on this curve, and two papers using the same data and model can differ "
  "by up to 0.05 AUC in British Columbia and 0.10 on Covertype on that choice alone.")
P("The discipline that follows is the one used here: derive the block size from the measured autocorrelation "
  "range, report the curve rather than a point, and say which point is being quoted.")

H("4.13 What produces the inflation: a controlled reproduction", 2)
P("Measuring an effect is not explaining it. Six synthetic experiments were run to find the smallest "
  "generative model that reproduces the observed 0.041-0.046 gap.")
P("Most plausible ingredients do not reproduce it. Spatial autocorrelation in the predictors, on its own, "
  "produces no inflation at all (Table 18):")
table(["Generative setting","Random CV minus true AUC"],
      [["Autocorrelated predictors, label = f(predictors)","-0.003 to +0.001"],
       ["Add an unobserved spatially autocorrelated term, weight 0.5","+0.018"],
       ["Same, weight 1.0","+0.008"],
       ["Same, weight 2.0","+0.016"],
       ["Long-range structure (range/domain = 0.25)","+0.005 to +0.012"],
       ["3 to 60 smooth continuous predictors","+0.000 to +0.006"]],
      "Table 18. Settings that fail to reproduce the empirical inflation.")
P("The first row is the important negative result. Data that is strongly spatially autocorrelated, modelled "
  "with random folds, can still yield an honest estimate, provided the predictors fully determine the label. "
  "Autocorrelation alone is not the mechanism.")
P("What does reproduce it is a specific combination: spatially coherent categorical predictors, which let the "
  "model identify where it is, together with an unobserved spatially autocorrelated component that drives part of "
  "the label. Each configuration was run on twenty independent seeds, not once (Table 19):")
table(["Categorical predictors","Mean gap","SD","Range","Positive"],
      [["3","+0.028","0.011","+0.008 to +0.053","20/20"],
       ["5","+0.027","0.010","+0.011 to +0.054","20/20"],
       ["8","+0.023","0.010","+0.008 to +0.044","20/20"],
       ["20","+0.010","0.004","+0.002 to +0.018","20/20"]],
      "Table 19. Twenty seeds per configuration. The inflation is positive in all eighty runs.")
P("This also explains why the two empirical cases differ in magnitude while sharing a mechanism: the size of "
  "the gap is set by how much of the label's spatial structure the predictors leave unexplained, not by the "
  "strength of autocorrelation in the predictors.")

H("4.14 The mechanism, tested on a real dataset by removing two features", 2)
P("The synthetic result is a sufficient condition found by construction. A cleaner test is available in a "
  "third dataset: California housing, 20,640 census tracts, target above the 80th percentile of median "
  "house value (20.0% positive). Six socio-economic predictors describe each tract. Latitude and longitude "
  "are also available, and can be given to the model or withheld - that is the only difference between the "
  "two columns below (Table 20).")
table(["Block size","Blocks","Without coordinates","With coordinates","Inflation without","Inflation with"],
      [["0.25 deg","518","0.9228","0.9396","+0.0049","+0.0280"],
       ["0.50 deg","176","0.9223","0.9304","+0.0053","+0.0371"],
       ["1.00 deg","55","0.9231","0.9266","+0.0045","+0.0410"]],
      "Table 20. Same task, same model, same target; only two predictor columns differ.")
P("Without coordinates the inflation is 0.005 - effectively nothing. The random-CV score and the spatial-CV "
  "score agree to within half a point at every block size. With coordinates added, the inflation is 0.028 to "
  "0.041, the same range measured on British Columbia and Covertype (Figure 5).")
figure("coordinate_ablation.png", "Figure 5. California housing: the same task with and without two coordinate "
       "columns. Left, spatial-CV scores against the random-CV baselines. Right, the measured inflation.", 6.4)
P("This is the mechanism claim from Table 19 demonstrated on real data with a single controlled change: "
  "autocorrelation in the predictors is not what inflates the score, the ability of the predictors to say "
  "where a sample is, is. Note also that the block-size dependence appears only in the coordinate-included "
  "column - 0.028 at 0.25 degrees rising to 0.041 at 1 degree - which is the family-of-numbers behaviour of "
  "Section 4.12, and it is absent when the model cannot identify location at all (Figure 6).")
figure("three_domains.png", "Figure 6. The same measurement on three unrelated datasets. In each case the features, the model and the target are fixed; only the split changes.", 6.2)
H("4.15 The same ablation on Covertype, and what it corrects", 2)
P("Section 4.14 supports a crisp story: give the model coordinates and the inflation appears; take them away and "
  "it does not. Running the same ablation on the second domain shows that story is too simple, and the "
  "correction matters for anyone tempted to apply the California recipe.")
P("Covertype has 54 predictors: 10 continuous terrain variables (elevation, slope, aspect, distances to water, "
  "road and fire, three hillshade indices), 4 wilderness-area indicators and 40 soil-type indicators. The last "
  "44 are categorical identifiers of place. Removing them all, in stages, and re-measuring at 5,000-row "
  "blocks (Table 21):")
table(["Predictors","Count","Random CV","Spatial CV","Inflation"],
      [["quantitative + soil + wilderness","54","0.9377","0.8985","+0.0392"],
       ["quantitative + soil","50","0.9332","0.8945","+0.0388"],
       ["quantitative only","10","0.9209","0.8823","+0.0386"]],
      "Table 21. UCI Covertype. Removing every categorical indicator of place leaves the inflation unchanged.")
P("The inflation moves by 0.0006 across the whole range. Deleting 44 of 54 predictors - every variable that "
  "names a region rather than describing a location - does not touch it.")
P("The explanation is that the remaining 10 predictors are themselves smooth spatial fields. Elevation and "
  "distance-to-water are continuous functions of position whose length scale is comparable to the "
  "autocorrelation range of the label; a model given only those ten variables can still identify roughly where "
  "a row sits, and it still fails to interpolate across a held-out block. California's six socio-economic "
  "predictors are not like that: median income and average occupancy vary within a block as much as between "
  "blocks, so once latitude and longitude are removed the model has no way to recover position.")
P("The refined statement, and the one we now consider correct, is this. What inflates the score is not the "
  "presence of coordinate columns, and not autocorrelation in the predictors as such, but whether the "
  "predictor set contains variables that are smooth functions of position at the length scale over which the "
  "label is autocorrelated. A categorical region id is the crudest such variable and the easiest to remove. A "
  "terrain covariate is the harder case, because it is both a legitimate geological predictor and a proxy for "
  "where the sample is, and no ablation can separate the two roles.")
H("4.16 Locatability: a correlate of the inflation, not a demonstrated cause", 2)
P("The verbal version of the claim - does the predictor set contain smooth functions of position? - can be made "
  "operational. Train a classifier to predict which spatial cell a sample came from, using only the features "
  "that will be available to the prospectivity model, and report how much better than chance it does. Call "
  "the ratio locatability. It is a direct measurement of the quantity the claim is about, and it takes minutes.")
P("Measured on the three datasets, using 25 cells in each case and a held-out third of the samples (Table 22):")
table(["Dataset","Predictors","Locatability","Coordinates given?","Measured inflation"],
      [["California","6 socio-economic","3.8x","no","+0.005"],
       ["California","6 socio-economic","high by construction","yes","+0.041"],
       ["UCI Covertype","10 terrain + 40 soil","22.5x","no","+0.041"],
       ["British Columbia","60 stream-sediment elements","22.6x","no","+0.046"]],
      "Table 22. Locatability, the accuracy of predicting a spatial cell from the model's own predictors, "
      "against the measured inflation. Chance is 0.04 in every row.")
P("Locatability separates the cases cleanly. Where the features can name the cell 22 times better than chance, "
  "the inflation is 0.041 to 0.046 - and deleting categorical identifiers does not touch it, because the "
  "continuous predictors carry the same information. Where they manage only 3.8 times chance, the inflation is "
  "0.005.")
P("The three-domain agreement is a correlation across four configurations, and we tried three times to turn it "
  "into something stronger. All three failed, and the failures are reported here because the difference between "
  "a correlate and a diagnostic is the whole difference between a hint and a rule.")
P("First, varying the granularity of a cell identifier that carries no information about the label: adding the "
  "identifier raised locatability from 18.0 to 24.3 and lowered the inflation from 0.0489 to 0.0413, and making "
  "it finer lowered the inflation further. Second, adding noise to coordinate features: locatability fell from "
  "25.0 to 17.9 while the inflation rose from 0.0031 to 0.0496. In both cases the manipulation changed two "
  "things at once - how well the features locate, and how much the model depends on the smooth predictors that "
  "were already there - and the second effect dominated (Table 23).")
table(["Manipulation","Locatability","Inflation","Direction"],
      [["no identifier","18.0","+0.0489","-"],
       ["10 km identifier","24.3","+0.0413","opposite"],
       ["1 km identifier","22.8","+0.0371","opposite"],
       ["coordinate noise 0 km","25.0","+0.0031","-"],
       ["coordinate noise 400 km","17.9","+0.0496","opposite"]],
      "Table 23. Two synthetic attempts to establish a monotone relationship. Locatability and inflation move "
      "in opposite directions in both.")
P("So the correct statement is weaker than the one we would like. Locatability distinguishes the four "
  "configurations of Table 22, but those configurations differ in more than locatability, and a direct "
  "manipulation of locatability does not reproduce the pattern. The quantity is worth reporting because it is "
  "cheap, interpretable, and was monotone across every real dataset measured - but it is a correlate of the "
  "inflation in this sample, not a demonstrated cause, and it should not be used as a decision rule.")
P("The practical consequence is a diagnostic rather than a recipe. Removing coordinates is decisive when the "
  "predictors are not spatial fields, as in the California case, and it is uninformative when they are, as in "
  "Covertype and in the geochemical data, where no predictor is a coordinate and the inflation is nonetheless "
  "0.046. In the second case the only available remedy remains blocked validation with a block size justified "
  "from the correlogram.")
P("These two manipulations point in opposite directions, and that is the honest report of an "
  "observational design: each one changed the residual's spatial structure at the same time as "
  "locatability, and the two effects ran against each other. A controlled experiment on synthetic data "
  "where the two can be set independently (this author, doi:10.5281/zenodo.25041231) finds that "
  "neither condition is sufficient on its own. A locatability as high as 39 times chance produced no "
  "inflation at all when the model's residual was independent, and a structured residual with low "
  "locatability produced almost none. Both together are necessary. The contradiction above is what "
  "the observational design produces when it varies both at once; this section should be read with "
  "that result in hand.")
H("4.17 Spatial leave-pair-out cross-validation changes almost nothing", 2)
P("Section 6 of an earlier draft of this work listed a limitation: block cross-validation removes "
  "autocorrelation leakage but not the pooling bias that spatial leave-pair-out (SLPO) cross-validation is "
  "designed to correct. That comparison was run rather than left as a caveat.")
P("For 300 test points (150 positive, 150 negative) drawn from the British Columbia data, each point was "
  "predicted by a model trained on every sample more than 25 km away. The pooled AUC over those 300 "
  "predictions, and the AUC restricted to pairs of test points that are themselves more than 25 km apart, "
  "are reported below (Table 24).")
table(["Estimator","AUC","Valid pairs"],
      [["Spatial block CV, 5 folds, 1 degree","0.8673","-"],
       ["Pooled AUC over leave-one-out predictions","0.8722","-"],
       ["SLPO, pairs separated by more than 25 km","0.8725","22,474"]],
      "Table 24. British Columbia, porphyry Cu.")
P("The pooling bias is -0.0003. It is not merely small; it is smaller than the third decimal place can "
  "resolve. Restricting the evaluation to mutually distant pairs, which is the more demanding comparison, "
  "moves the estimate by 0.0003 in the direction opposite to the one the correction was designed to fix.")
P("Two caveats. This is measured at one exclusion distance and on 300 test points, so it bounds the effect "
  "rather than proving it absent at all scales; and block CV (0.8673) sits below both, which suggests its "
  "larger loss comes from discarding data during training rather than from pooling. The honest conclusion is "
  "that on this data the elaborate estimator and the simple one agree, and the simple one is much cheaper.")

H("5. Discussion", 1)
P("The single most actionable result is that spatial cross-validation is a family indexed by block size, "
  "not a number. The same data and model give an inflation of 0.007 or 0.111 depending on that choice alone. "
  "Any paper reporting a spatial CV score without the block size and its justification is quoting an arbitrary "
  "point, and the field has no convention for which point to quote.")
P("The evaluation choice dominates the feature choice by an order of magnitude. Task definition (-0.205), distance "
  "thresholds (-0.092), transfer regime (-0.11 to -0.055), block size (-0.049) and split scheme (+0.046) all exceed "
  "every feature-engineering result (+0.013 at best, -0.016 at worst) and the model choice (-0.008).")
P("Spatial cross-validation is necessary but not sufficient. It removes the leakage random splits introduce, and it "
  "is the number recent work calls honest. But a holdout that withholds the deposits themselves halves the apparent "
  "skill again. A paper reporting spatial CV alone is still overstating what the map can do.")
P("The coordinate ablation is the most economical demonstration in this paper: two columns removed, and an "
  "inflation of 0.041 becomes 0.005. Anyone can run that test on their own data in an afternoon, and it tells "
  "them whether they have the problem at all.")
P("The three inflations are not a geoscience phenomenon. The Covertype replication reproduces the same four-to-five-point evaluation gap, the same collapse under cross-region transfer (down to 0.399 in one direction, below chance), and the same insensitivity to feature choice. What varies between fields is only the size of the autocorrelation range, and therefore how large a block has to be before the leak closes.")
P("Transferability is a property of the deposit type, but it is a floor and not a ceiling. Porphyry Cu crosses a "
  "border at 0.796 with no local data; epithermal and skarn reach only 0.62 and 0.60. That ranking is real. What is "
  "not fixed is the level: a tenth of the local labels lifts epithermal to 0.775 and skarn to 0.780, so the limiting "
  "factor is how many local assays exist, not how the elements were harmonised. Deposits whose footprint is small relative to sampling resolution cannot be found by "
  "this class of method, and the learning curve says this is a data-density limit rather than a modelling one.")

# ---------- 6 局限 ----------
H("5.1 A protocol, if the result is taken seriously", 2)
P("Stating that a number is ill-defined is not useful without a replacement. The following is what we would "
  "require of a spatial predictive model, and what we did here.")
for txt in [
 "Measure the autocorrelation range before choosing anything. A correlogram of the target, or of the "
 "predictors, gives the scale at which observations stop being redundant. It costs minutes.",
 "Set the block size from that range, not from the sample count, and state both the range and the block "
 "size in the paper. If blocks are too few to estimate anything, say so rather than shrinking them.",
 "Report the block-size curve, not a single point. Three block sizes spanning the range are enough to show "
 "whether the estimate is stable or still moving.",
 "Distinguish the split choice from the target-withholding test. Withholding the targets of interest is a "
 "different and stronger question; on our data it halved the apparent skill that blocked CV still credited.",
 "Give intervals that resample spatial units. Resampling observations understates uncertainty whenever "
 "observations are clustered, which is the whole reason for blocking.",
 "Report precision against the base rate, not AUC alone. At a 2.85% positive rate an AUC of 0.88 and a "
 "precision of 0.17 describe the same model, and only the second one is actionable.",
]:
    doc.add_paragraph(txt, style="List Number")
P("None of this is novel in isolation; each item appears somewhere in the spatial statistics literature. What "
  "the measurements here add is that skipping them is not a minor presentation issue. The quantity being "
  "estimated moves by more than a tenth of an AUC point depending on how the first two steps are done.")

H("6. Limitations", 1)
for txt in [
 "The catchment label uses the nearest reach rather than a full flow-accumulation model, and lake sediments are pooled with stream sediments despite more diffuse catchments.",
 "Spatial leave-pair-out cross-validation was implemented; it agrees with block CV to within 0.0003 on this data, at one exclusion distance and 300 test points.",
 "The WoE baseline is a plain implementation (equal-frequency bins, Laplace smoothing); fuzzy or regularised variants would score higher, shrinking the reported margin.",
 "Cross-survey comparability was assessed only by per-element median ratios. No reference materials, no detection-limit alignment, no model of digestion effects.",
 "There is no quantitative model linking deposit size to sampling resolution. The Ni-Cu failure is explained qualitatively; a detection-probability curve would be more useful.",
 "Only 115 blocks at 1 degree; within-block correlation remains.",
 "Negatives are samples at least 10 km from a known occurrence, not confirmed absences. The design is case-control, so AUC measures separation from unlabeled background; under positive-unlabeled sampling its absolute value is biased upward by an amount that depends on the unknown prevalence. The comparisons here apply every protocol to the same negatives, so the differences remain interpretable even when the absolute AUC does not.",
 "Dozens of comparisons are reported without a multiple-comparison correction. Where intervals are given "
 "they show which differences survive; where they are not, a reader should assume the difference may not.",
 "The synthetic reproduction identifies sufficient conditions for the inflation, not necessary ones; the "
 "reported configuration was reached by eliminating several plausible alternatives, and its mean gap is below the empirical range.",
 "The block-size curve is reported as a sensitivity analysis, but no principled rule exists for choosing the "
 "point on it; the correlogram gives a lower bound, not an optimum.",
 "The deposit-type ranking is stable only for porphyry Cu. The remaining five reorder between label "
 "definitions and have overlapping intervals.",
]:
    p = doc.add_paragraph(txt, style="List Number")

# ---------- 7 结论 ----------
H("7. Conclusion", 1)
P("On a fully public dataset covering an entire jurisdiction, the number a prospectivity map is usually judged by is "
  "inflated three times over. Random cross-validation is the best known and the smallest of the three. Withholding "
  "the deposits themselves costs more. And almost everything an analyst might add - ratios, geology, anomalies, "
  "better labels - changes the score by less than the noise. What survives is narrower and more useful: a map with "
  "a stated coverage guarantee that finds roughly one known deposit per three sites checked in the top 17% of the "
  "area, applied only to deposit types whose footprint the sampling density can resolve.")

# ---------- 可用性 ----------
H("Acknowledgements", 1)
P("This work received no specific grant from any funding agency in the public, commercial or not-for-profit "
  "sectors. The author declares no competing interests, and is not aware of any financial or personal "
  "relationship that could be seen to influence the work.")
P("All data used here are public. The author thanks the British Columbia Geological Survey and the British "
  "Columbia Ministry of Energy, Mines and Petroleum Resources for the regional geochemical survey, the United "
  "States Geological Survey for the National Geochemical Survey and the Mineral Resources Data System, and the "
  "HydroSHEDS consortium for HydroRIVERS. The analysis depends on scikit-learn, pandas, PySAL, NumPy and "
  "matplotlib, and on the open-source maintainers of all of them.")
H("Data and code availability", 1)
P("Data: BC Geological Survey GeoFile 2020-08; DataBC MINFILE; USGS OFR 2004-1001; USGS MRDS; HydroRIVERS v1.0. "
  "Code, figures and every number in this manuscript: https://github.com/beici-dev/bc-prospectivity (MIT). "
  "CPU only, roughly six minutes end to end; a GitHub Actions workflow re-runs the pipeline on every push and "
  "fails if the headline AUC drops below 0.85. Archived release: https://doi.org/10.5281/zenodo.24958028. Every number in this manuscript comes from a single entry point (src/51_family_canonical.py and its siblings); earlier drafts of this work quoted family scores that differed between scripts, and that inconsistency has been removed. The standard open-source implementation of this workflow, "
  "eis_toolkit [28], is audited in the repository.")

# ---------- 参考 ----------
H("References", 1)
refs = [
 '1. Santibanez-Leal, F. (2026). ProspectMap: the two ways a mineral prospectivity map lies, quantified on the real US Mississippi-Valley-type belt. Zenodo. https://doi.org/10.5281/zenodo.21519008',
 '2. Dong, Y.-L., et al. (2024). Deep Forest Modeling: an interpretable deep learning method for mineral prospectivity mapping. Journal of Geophysical Research: Machine Learning and Computation, 1, e2024JH000311. https://doi.org/10.1029/2024jh000311',
 '3. Li, Q., et al. (2024). Mineral prospectivity mapping using semi-supervised machine learning. Mathematical Geosciences, 57, 275-305. https://doi.org/10.1007/s11004-024-10161-6',
 '4. Parsa, M., et al. (2025). Class label representativeness in machine learning-based mineral prospectivity mapping. Natural Resources Research, 34, 1901-1925. https://doi.org/10.1007/s11053-025-10468-z',
 '5. Nidhi, D., et al. (2026). Mineral prospectivity mapping under extreme imbalance using contrastive embeddings balanced learning. Discover Computing, 29. https://doi.org/10.1007/s10791-026-10192-z',
 '6. Amirajlo, P., et al. (2026). Ensemble machine learning strategies for mineral prospectivity mapping under data scarcity. Scientific Reports, 16. https://doi.org/10.1038/s41598-026-40125-1',
 '7. Wang, Z. (2026). Uncertainty quantification of deep learning algorithms for mineral prospectivity mapping. Geoscientific Model Development, 19, 8755-8777. https://doi.org/10.5194/gmd-19-8755-2026',
 '8. Ahn, S., et al. (2026). Uncertainty-aware mineral prospectivity mapping with positive-unlabeled learning and conformal calibration. Natural Resources Research. https://doi.org/10.1007/s11053-026-10778-w',
 '9. Radocaj, D., et al. (2025). A comparative assessment of regular and spatial cross-validation in subfield machine learning predictions. Eng, 6(10), 270. https://doi.org/10.3390/eng6100270',
 '10. Aguilar-Ruiz, J. S., et al. (2026). Irredundant k-fold cross-validation for reliable, scalable and energy-efficient model evaluation. Machine Learning with Applications, 25, 101001. https://doi.org/10.1016/j.mlwa.2026.101001',
 '11. Mekonnen, E., et al. (2026). Enhancing machine learning-based gully erosion susceptibility modeling using a prediction-oriented spatial cross-validation scheme. Environmental Challenges, 22, 101418. https://doi.org/10.1016/j.envc.2026.101418',
 '12. Chand, R., et al. (2026). Explainable machine learning for climate change attribution and hotspot identification with spatial cross-validation. Scientific Reports, 16. https://doi.org/10.1038/s41598-026-57382-9',
 '13. Luo, Y., et al. (2026). Stratified Monte Carlo sampled weights-of-evidence for gold prospectivity mapping in the Yilgarn Craton. Minerals, 16, 629. https://doi.org/10.3390/min16060629',
 '14. Sabbaghi, H., et al. (2023). Data-driven logistic function for weighting of geophysical evidence layers in mineral prospectivity mapping. Journal of Applied Geophysics, 212, 104986. https://doi.org/10.1016/j.jappgeo.2023.104986',
 '15. Xiao, F., et al. (2025). Three-dimensional prospectivity modeling of the Jinshan Ag-Au deposit, southern China, by weights-of-evidence. Journal of Earth Science, 36, 2038-2057. https://doi.org/10.1007/s12583-023-1822-6',
 '16. Chen, Y., et al. (2026). Spatially constrained mineral prospectivity modeling with a programmable photonic deep extreme learning machine. Ore Geology Reviews, 199, 107671. https://doi.org/10.1016/j.oregeorev.2026.107671',
 '17. Mohamed, T., et al. (2026). Geological reliability in deep learning mineral prospectivity mapping: a review. Minerals, 16, 1066. https://doi.org/10.3390/min16101066',
 '18. Yousefi, M., & Carranza, E. J. M. (2015). Fuzzification of continuous-value spatial evidence for mineral prospectivity mapping. Computers & Geosciences, 74, 97-109.',
 '19. Zhang, S., et al. (2024). Interpretable machine learning for geochemical anomaly delineation in the Yuanbo Nang district. Minerals, 14, 500. https://doi.org/10.3390/min14050500',
 '20. Zhang, Q., et al. (2024). Manifold learning-based UMAP method for geochemical anomaly identification. Geochemistry, 84, 126157. https://doi.org/10.1016/j.chemer.2024.126157',
 '21. Farhadi, S., et al. (2022). Combination of machine learning algorithms with the concentration-area fractal method for soil geochemical anomaly delineation. Minerals, 12, 689. https://doi.org/10.3390/min12060689',
 '22. Lawley, C. J. M., et al. (2022). Geochemical and mineralogical data for the US Midcontinent. Ore Geology Reviews. https://doi.org/10.1016/j.oregeorev.2021.104635',
 '23. Bonham-Carter, G. F. (1994). Geographic Information Systems for Geoscientists: Modelling with GIS. Pergamon.',
 '24. Agterberg, F. P., & Cheng, Q. (2002). Conditional independence test for weights-of-evidence modeling. Natural Resources Research, 11, 249-255.',
 '25. Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical or phylogenetic structure. Ecography, 40, 913-929.',
 '26. Rodriguez-Galiano, V., et al. (2015). Machine learning predictive models for mineral prospectivity. Ore Geology Reviews, 71, 804-818.',
 '27. Carranza, E. J. M. (2008). Geochemical Anomaly and Mineral Prospectivity Mapping in GIS. Elsevier.',
 '28. GispoCoding & Geological Survey of Finland. eis_toolkit. https://github.com/GispoCoding/eis_toolkit',
]
for i, r in enumerate(refs, 1):
    # the entries already carry their own number, so strip it rather than printing it twice
    prefix = f"{i}. "
    body = r[len(prefix):] if r.startswith(prefix) else r
    p = doc.add_paragraph(f"{i}. {body}")
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    for run in p.runs: run.font.size = Pt(10)

out = ROOT/"MANUSCRIPT.docx"
doc.save(out)
print("已保存", out, round(out.stat().st_size/1024,1), "KB")