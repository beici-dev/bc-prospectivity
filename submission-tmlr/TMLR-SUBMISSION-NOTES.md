# TMLR submission notes

## Why TMLR

- Diamond open access: no APC, no submission fee, no page charges. The constraint that ruled out MLST
  (USD 3,350) does not apply.
- Scope match, verbatim from the editorial policies: "experimental and/or theoretical studies yielding
  new insight into the design and behavior of learning in intelligent systems", "accounts of applications
  of existing techniques that shed light on the strengths and weaknesses of the methods", and
  "reproducibility studies of previously published results or claims". The paper is the second and third
  of those.
- Acceptance criteria are explicitly about the evidence, not significance: "Papers should be accepted if
  they meet the criteria, even if the contribution or significance of the work is modest." The paper's
  contribution is modest and the evidence is dense.
- Reviews are public and the paper becomes public when review starts, so the work is visible during review
  rather than after publication.

## Before submitting

1. OpenReview profile with Education & Career History filled in. Conflicts are computed from it.
2. The PDF is anonymised: author block replaced, repository link and DOI removed. Verified: zero
   occurrences of the author handle, email, ORCID, repository URL or DOI.
3. Recommend an action editor. Look through the TMLR editorial board for someone whose work touches
   model evaluation, cross-validation, data leakage, or spatial / scientific ML. The submission form asks
   for one; a mismatch here is a common reason for a slow desk decision.
4. Do not submit anywhere else in parallel. TMLR requires no parallel archival submission. The Zenodo
   archive and the dev.to write-up are not archival peer-reviewed venues, so they do not conflict.

## Abstract for the submission form

Cross-validation with randomly drawn folds is the default way to report the skill of a spatial classifier,
and on autocorrelated data it overstates that skill. We measure three such inflations on three unrelated
public tasks: porphyry-Cu prospectivity from 65,008 stream-sediment samples and 15,142 occurrences in
British Columbia, forest cover from 581,012 points in the UCI Covertype benchmark, and house value from
20,640 California census tracts.

Replacing a random split with 1-degree blocks moves AUC from 0.931 to 0.881 on the geochemical data and
from 0.940 to 0.899 on Covertype; the Covertype gap resamples to +0.0413, 95% interval [+0.0347, +0.0484],
positive in all 300 block-bootstrap replicates. Blocked validation is itself optimistic: withholding every
sample within 25 km of all 195 known deposits drops top-10% capture from 62.7% to 34.2% and apparent lift
from 6.3x to 3.4x. Five feature-engineering attempts moved AUC by -0.016 to +0.013, inside noise.

Two results cut against standard advice. Whether the predictors can locate a sample tracks the inflation:
predicting a spatial cell from the features succeeds 22.6 times better than chance on the geochemical data
and 22.5 times on Covertype, where the inflation is 0.039 to 0.050 and deleting categorical location
identifiers does not touch it, against 3.8 times on California, where it is 0.005 without coordinates. This
is a correlate, not a demonstrated cause: two direct manipulations moved the inflation the other way. And
the spatial-CV score is a family of numbers - on Covertype 0.007 to 0.111 with only the block size changed
- so it is undefined without a justified block size.

Across six deposit families the method is deposit-scale dependent, from 0.876 for porphyry Cu to 0.619 for
magmatic Ni-Cu; a conformal layer covering 16.9% of the province captures 68.1% of known deposits at 31.2%
precision against a 7.75% base rate.

## Keywords

spatial cross-validation; data leakage; model evaluation; spatial autocorrelation; reproducibility;
prospectivity mapping

## If TMLR declines

Two zero-cost fallbacks, both subscription-model journals with no author charge:

- Mathematical Geosciences (Springer): "no APC charges apply" under the subscription model.
- Computers & Geosciences (Elsevier): "No publication fee charged to authors."

Both are paywalled, so the preprint and repository remain the visible route.


## Action editor: three candidates

The board is large and the submission form only asks you to *recommend* an editor; the editors-in-chief
assign. Picking someone close but not exact is fine, picking someone clearly unrelated is a common cause
of a slow desk decision.

From the published board listing, the closest matches to this paper are:

1. **Jana Doppa** (Washington State University). Listed interests include "conformal prediction and
   uncertainty quantification, robust machine learning, ai for science and engineering". The paper has a
   conformal section and is AI-for-science; this is the best single fit on the published list.
2. **Seungjin Choi** (aSSIST University). "Uncertainty quantification, probabilistic models, distribution
   shift, conformal prediction". Distribution shift is the closest listed topic to the question the paper
   asks about generalisation.
3. **A. Feder Cooper** (Yale University). Listed under machine learning systems and evaluation. If what you
   want emphasised is the evaluation-methodology framing rather than the conformal one, this is the fit.

Before submitting, scan the full board yourself for anyone working on spatial statistics, geostatistics or
scientific ML evaluation - the published list is long and the interest strings are keyword lists, so a
better match may exist that these three miss.
