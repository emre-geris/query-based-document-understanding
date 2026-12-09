# One-time test-split evaluation (9 Dec 2026)

The routers were fixed on train/val before this run (CLAUDE.md, Phase 7 C and A); nothing below
was used to choose anything. Test split, scheme v2: 2,321 questions (ChartQA 488, DocVQA 1,056,
InfographicVQA 579, TAT-DQA 198). Score = each dataset's primary metric × 100; 95% CIs from the
paired bootstrap over documents (TAT-DQA by annual report). Rerun floor: re-running a path with
identical settings moves dataset means by up to ~0.3 points; differences within it are
unresolved.

## Commands

```powershell
# three-way router (the project's core): S1-S4, LightGBM, budget always-hybrid x 0.75
uv run qdu router two-stage --budget hybrid:0.75 --split test --name final-ts3-hybrid-0.75
# four-path router (vision-low added): budget always-vision x 0.8
uv run qdu router two-stage --labels results/full-vision-low-qwen3.5-4b/labels.csv `
  --paths text,vision,hybrid,vision-low --budget vision:0.8 --split test --name final-ts4-vision-0.8
uv run qdu router evaluate --split test --choices runs/routers/final-ts3-hybrid-0.75/final-ts3-hybrid-0.75-test.csv [--baseline always-vision]
uv run qdu router evaluate --labels results/full-vision-low-qwen3.5-4b/labels.csv --split test `
  --choices runs/routers/final-ts4-vision-0.8/final-ts4-vision-0.8-test.csv [--baseline always-vision]
uv run qdu router lodo --on test
uv run qdu router lodo --labels results/full-vision-low-qwen3.5-4b/labels.csv `
  --paths text,vision,hybrid,vision-low --budget vision:0.8 --on test --out runs/lodo/lodo4_test.csv
```

Both routers were retrained from the committed label tables; their thresholds came out identical
to the saved val routers (three-way t1 0.10, t2 0.05, t3 0.0349; four-path t1 0.05, t2 0.10,
t3 0.2406, t4 0.0459).

## In-domain (test)

| test (2,321 q) | score | C s | B s | tokens | score − hybrid | C − hybrid | score − vision | C − vision |
|---|---|---|---|---|---|---|---|---|
| always-text | 59.0 | 1.05 | 0.49 | 634 | −25.2 [−27.9, −22.6] | −1.17 | −25.7 | −0.32 |
| always-vision | 84.7 | 1.37 | 1.37 | 2,886 | +0.5 [−0.5, +1.4] | −0.85 | – | – |
| always-hybrid | 84.2 | 2.21 | 1.66 | 3,465 | – | – | −0.5 [−1.4, +0.5] | +0.85 |
| always-vision-low | 77.4 | 0.46 | 0.46 | 830 | −6.8 [−8.6, −5.0] | −1.75 | −7.3 | −0.90 |
| oracle (3 paths) | 88.6 | 1.09 | 0.82 | 1,572 | +4.4 [+3.5, +5.3] | −1.13 | +3.9 | −0.28 |
| **three-way router** | **85.0** | **1.52** | 1.40 | 2,890 | **+0.8 [−0.1, +1.6]** | **−0.70 [−0.76, −0.65] (−32%)** | +0.3 [−0.0, +0.7] | +0.15 [+0.12, +0.18] |
| **four-path router** | **84.0** | **1.05** | 0.98 | 1,995 | **−0.2 [−1.3, +0.9]** | **−1.16 [−1.27, −1.06] (−52%)** | −0.7 [−1.3, −0.1] | −0.31 [−0.40, −0.24] |

Paths chosen: three-way text 1%, vision 97%, hybrid 3% (7% of questions pay OCR); four-path
text 2%, vision 68%, vision-low 30%, hybrid 0% (2% pay OCR).

Per dataset, against always-hybrid (score; C s):

| dataset | three-way | four-path |
|---|---|---|
| ChartQA | +2.7 [+0.6, +4.7]; −0.21 | +1.6 [−0.6, +3.8]; −0.21 |
| DocVQA | −0.3 [−1.2, +0.6]; −0.78 | −0.7 [−1.9, +0.4]; −1.45 |
| InfographicVQA | +2.3 [+0.1, +4.6]; −1.03 | +0.9 [−2.3, +3.6]; −1.36 |
| TAT-DQA | **−2.9 [−5.6, −0.5]**; −0.53 | **−5.3 [−8.6, −1.8]**; −1.41 |

On TAT-DQA the val result does not hold: on val the three-way router matched hybrid (+0.2) and
beat always-vision (+1.8 [+0.1, +3.7]); on test it is 2.9 points below hybrid and +3.0 [−0.3,
+7.6] over vision (CI includes 0). TAT-DQA test has 198 questions from few reports, so its CIs
are wide; the hybrid head sends few questions to hybrid (val shares were chosen for the whole
mix, where hybrid rarely pays off).

## Unseen data: leave one dataset out (test)

Each dataset held out in turn: fitted on the other datasets' train, thresholds on their val,
scored on the held-out dataset's test questions.

| held out | three-way: score − hybrid; C − hybrid | four-path: score − hybrid; C − hybrid |
|---|---|---|
| ChartQA | +2.5 [+0.4, +4.5]; −0.19 | +2.7 [+0.6, +4.7]; −0.21 |
| DocVQA | −0.2 [−1.0, +0.7]; −0.74 | −0.4 [−1.6, +0.6]; −1.29 |
| InfographicVQA | +1.5 [−1.1, +3.9]; −0.88 | **−7.3 [−11.3, −3.6]**; −1.59 |
| TAT-DQA | **−4.8 [−9.3, −0.8]**; −0.38 | **−7.9 [−12.8, −3.0]**; −1.70 |

As on dev: on unseen page kinds the three-way router stays near hybrid on three datasets by
sending almost everything to vision, and misses on TAT-DQA, where hybrid matters; the
resolution decision of the four-path router does not transfer (InfographicVQA, TAT-DQA).

## Success criteria (October pre-presentation)

| criterion | result (test unless noted) | met? |
|---|---|---|
| 1. ≥ 25% lower C cost than always-hybrid with ≤ 1 point loss (lower CI end above −1) | three-way: −32% cost, +0.8 [−0.1, +1.6] | **yes** |
|  | four-path: −52% cost, −0.2 [−1.3, +0.9] | point estimate yes; **lower CI end −1.3, so not under the strict rule** |
| 2. Evidence-location signal (S4) gain, CI excludes 0 | val ablation: +0.001 AUC [−0.009, +0.011] | **no** |
| 3. TAT-DQA: more accurate than always-text, cheaper than always-hybrid | three-way vs text −0.2 [−4.7, +4.2]; C 2.35 vs 2.88 s (−0.53 [−0.70, −0.41]) | **cheaper yes, more accurate no** |
| 4. Router decision < 50 ms | S1–S4 median 0.15 ms per question (laptop CPU); OCR and layout charged separately in C | **yes** |
| Unseen data (LODO, replaces the TAT-DQA-only test) | three-way at or above hybrid's score (point estimates −0.2 to +2.5) on 3 of 4 held-out datasets at 29–32% lower cost; TAT-DQA −4.8 [−9.3, −0.8] | **partly** |
| Stricter: against always-vision | three-way +0.3 [−0.0, +0.7] but +0.15 s; four-path −0.7 [−1.3, −0.1] at −23% | **no** (vision is not dominated) |

Scenarios B and A against always-hybrid: three-way B 1.40 vs 1.66 s (−16%), tokens 2,890 vs
3,465 (−17%); four-path B 0.98 s (−41%), tokens 1,995 (−42%). The 25% claim holds in scenario C
only for the three-way router; the four-path router clears 25% in C, B and A.

**In one sentence:** on held-out test data the three-way router is as accurate as always-hybrid
(+0.8, CI [−0.1, +1.6]) at 32% lower end-to-end cost, which meets the primary criterion; adding a
quarter-resolution path halves the cost at the same point estimate, with a wider CI; neither
router beats always-vision, and neither generalises to TAT-DQA-like pages it has not seen.
