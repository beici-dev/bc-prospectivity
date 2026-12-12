# Decisions

Dated records of the forks in the road, what was chosen, and what it cost.

## 2026-12-09 — Hold out the ground, not only the deposit points

**The problem.** The first version of the target-withheld test removed the deposit labels and reported 62.7% capture, which looked like the model was fine. Removing every sample within 25 km of a deposit from training as well dropped it to 34.2%. The deposit point is not the leak; the geochemical halo around it is.

**The choice.** Table 3 now reports both rows, their sample sizes (1397 and 117) and Wilson intervals. The two intervals do not overlap, so the drop is real rather than an artefact of the smaller test set.

## 2026-12-11 — The number audit was weaker than it claimed

**The problem.** The audit matched decimals with the pattern \d+\.\d{2,4}, so every percentage written with one decimal place was never extracted and never checked. It also compared at coarser precision than the manuscript writes, so 7.82 matched any 8 in any file.

**The choice.** Widened to one to four decimals, added proportion-to-percentage matching, and never compared at a precision coarser than the manuscript's own. The count went from 202 to 240 and one wrong number surfaced: 15.4 should have been 15.5.

## 2026-12-11 — Section 4.16 points forward to the experiment that resolves it

**The problem.** The two manipulations in 4.16 move the inflation in opposite directions. Reported alone that is an open puzzle. It is now a puzzle with an answer, published separately.

**The choice.** Added a cross-reference to doi:10.5281/zenodo.25040929 rather than rewriting 4.16, because the observation is still correct and the resolution belongs to the other paper.

## 2026-12-13 — The map was rebuilt for print

**The problem.** The prospectivity map used a hand-built blue-to-red ramp on a near-black
background, at 160 dpi, with the title burnt into the image. That combination fails three ways: the
colour ramp is not perceptually ordered, so equal steps in probability do not read as equal steps;
it is unreadable for a deuteranope; and a two-page journal figure in solid black prints as a page of
toner. The 1,813 grey occurrence rings were invisible against it.

**The choice.** Rebuilt with SciencePlots (`['science', 'no-latex']`, because the default style
requires LaTeX and LaTeX is not a dependency of this repository) and Crameri's `batlow` colormap via
`cmcrameri`. White ground, perceptual ramp that stays ordered in greyscale, dark-edged markers that
survive being scaled to a column width, aspect ratio corrected for 54 degrees north, 400 dpi, and no
title inside the image — the caption carries it.

The other five figures already had white ground and readable type; they keep their styling and their
baked-in titles are a smaller offence than rebuilding five scripts for it.
