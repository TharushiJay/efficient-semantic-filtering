# Experiment 3 results: estimated vs. measured metrics of the selected schedules

98 distinct selected schedules (from 108 selections), all three datasets. Measured precision and recall are computed on each schedule's own output for the 900 images outside the profiling sample (without the sample's reference positives), against the ground truth. Costs are for those 900 images. E0 reproduces the stored estimates exactly for every schedule.

Cell format: mean estimated → mean measured; MAE; number of schedules where the estimate is conservative (measured ≥ estimated for precision/recall). For cost: median measured/estimated ratio [min–max] and number with measured ≤ estimated, over schedules that call an LLM.


## Table F: overall and per dataset

| Group | n | Precision | Recall | Cost ($, 900 images) |
|---|---|---|---|---|
| All selected | 98 | 0.36 → 0.51; MAE 0.18; ≥ est 77/98 | 0.56 → 0.92; MAE 0.37; ≥ est 95/98 | 0.126 → 0.127; ratio 1.04 [0.41–6.16]; ≤ est 21/70 |
| STL-10 | 34 | 0.52 → 0.66; MAE 0.17; ≥ est 25/34 | 0.65 → 0.95; MAE 0.30; ≥ est 34/34 | 0.106 → 0.106; ratio 1.00 [0.41–2.18]; ≤ est 10/24 |
| COCO | 33 | 0.27 → 0.44; MAE 0.17; ≥ est 27/33 | 0.50 → 0.87; MAE 0.37; ≥ est 31/33 | 0.160 → 0.164; ratio 1.14 [0.87–4.06]; ≤ est 6/24 |
| FSC-147 | 31 | 0.28 → 0.43; MAE 0.19; ≥ est 25/31 | 0.51 → 0.95; MAE 0.45; ≥ est 30/31 | 0.111 → 0.113; ratio 1.06 [0.80–6.16]; ≤ est 5/22 |
| Random draws (Exp. 1, COCO) | 90 | 0.11 → 0.48; MAE 0.37; ≥ est 89/90 | 0.26 → 0.59; MAE 0.34; ≥ est 90/90 | 0.066 → 0.067; ratio 1.04 [0.12–3.97]; ≤ est 33/84 |

## By weight setting (a schedule counts once per setting that selected it)

| Group | n | Precision | Recall | Cost ($, 900 images) |
|---|---|---|---|---|
| Precision | 27 | 0.55 → 0.82; MAE 0.33; ≥ est 23/27 | 0.28 → 0.84; MAE 0.56; ≥ est 27/27 | 0.350 → 0.350; ratio 1.00 [0.80–1.26]; ≤ est 14/26 |
| Recall | 27 | 0.21 → 0.24; MAE 0.06; ≥ est 16/27 | 0.76 → 0.99; MAE 0.23; ≥ est 26/27 | 0.063 → 0.067; ratio 1.94 [0.41–6.16]; ≤ est 3/26 |
| Cost | 27 | 0.29 → 0.48; MAE 0.19; ≥ est 26/27 | 0.46 → 0.90; MAE 0.44; ≥ est 27/27 | – (all free) |
| Balanced | 27 | 0.36 → 0.50; MAE 0.16; ≥ est 19/27 | 0.67 → 0.93; MAE 0.27; ≥ est 25/27 | 0.059 → 0.060; ratio 1.05 [0.80–2.84]; ≤ est 6/25 |

## By schedule type

| Group | n | Precision | Recall | Cost ($, 900 images) |
|---|---|---|---|---|
| Emb–LLM pair (AND) | 4 | 0.50 → 0.65; MAE 0.21; ≥ est 3/4 | 0.21 → 0.78; MAE 0.57; ≥ est 4/4 | 0.017 → 0.014; ratio 0.89 [0.80–1.26]; ≤ est 3/4 |
| Emb–LLM pair (OR) | 32 | 0.14 → 0.16; MAE 0.04; ≥ est 18/32 | 0.73 → 1.00; MAE 0.27; ≥ est 32/32 | 0.011 → 0.015; ratio 1.79 [0.41–6.16]; ≤ est 2/32 |
| LLM–LLM pair (AND) | 3 | 0.54 → 0.95; MAE 0.41; ≥ est 3/3 | 0.24 → 0.70; MAE 0.46; ≥ est 3/3 | 0.212 → 0.193; ratio 0.91 [0.87–0.94]; ≤ est 3/3 |
| LLM–LLM pair (OR) | 2 | 0.81 → 0.87; MAE 0.06; ≥ est 2/2 | 0.93 → 0.99; MAE 0.06; ≥ est 2/2 | 0.017 → 0.017; ratio 0.98 [0.92–1.04]; ≤ est 1/2 |
| Repeated LLM | 29 | 0.60 → 0.85; MAE 0.30; ≥ est 25/29 | 0.51 → 0.90; MAE 0.40; ≥ est 26/29 | 0.388 → 0.391; ratio 1.00 [0.99–1.07]; ≤ est 12/29 |
| Single embedding | 28 | 0.29 → 0.47; MAE 0.18; ≥ est 26/28 | 0.47 → 0.90; MAE 0.44; ≥ est 28/28 | – (all free) |

## By query type

| Group | n | Precision | Recall | Cost ($, 900 images) |
|---|---|---|---|---|
| Atomic | 30 | 0.19 → 0.41; MAE 0.23; ≥ est 22/30 | 0.44 → 0.91; MAE 0.47; ≥ est 30/30 | 0.078 → 0.080; ratio 1.30 [0.80–4.06]; ≤ est 5/20 |
| Disjunction | 34 | 0.31 → 0.46; MAE 0.18; ≥ est 25/34 | 0.55 → 0.93; MAE 0.38; ≥ est 34/34 | 0.105 → 0.106; ratio 1.09 [0.80–6.12]; ≤ est 6/25 |
| Negation | 34 | 0.55 → 0.66; MAE 0.12; ≥ est 30/34 | 0.67 → 0.94; MAE 0.27; ≥ est 31/34 | 0.188 → 0.190; ratio 1.04 [0.41–6.16]; ≤ est 10/25 |

## By reference positives in the profiling sample

| Group | n | Precision | Recall | Cost ($, 900 images) |
|---|---|---|---|---|
| < 15 | 49 | 0.20 → 0.41; MAE 0.22; ≥ est 41/49 | 0.44 → 0.90; MAE 0.47; ≥ est 49/49 | 0.101 → 0.103; ratio 1.09 [0.80–6.16]; ≤ est 8/35 |
| 15–50 | 41 | 0.45 → 0.54; MAE 0.14; ≥ est 28/41 | 0.63 → 0.94; MAE 0.30; ≥ est 39/41 | 0.102 → 0.104; ratio 1.04 [0.41–2.18]; ≤ est 8/29 |
| > 50 | 8 | 0.90 → 0.96; MAE 0.06; ≥ est 8/8 | 0.88 → 0.98; MAE 0.11; ≥ est 7/8 | 0.398 → 0.398; ratio 1.00 [0.92–1.05]; ≤ est 5/6 |

## Rank correlation (Spearman) between estimated and measured, per breakdown step

The optimizer only needs the order of candidates to be right, so this shows whether the estimates rank schedules correctly. Cells: E0 / E1 / E2.

| Group | Precision | Recall | Cost |
|---|---|---|---|
| All selected | 0.76 / 0.92 / 0.96 | 0.47 / 0.65 / 0.58 | 0.99 / 1.00 / 1.00 |
| STL-10 | 0.83 / 0.91 / 0.96 | 0.49 / 0.57 / 0.63 | 0.99 / 1.00 / 1.00 |
| COCO | 0.74 / 0.97 / 0.98 | 0.67 / 0.83 / 0.84 | 0.99 / 1.00 / 1.00 |
| FSC-147 | 0.65 / 0.88 / 0.94 | 0.22 / 0.38 / 0.14 | 1.00 / 0.99 / 0.99 |
| Random draws (COCO) | -0.01 / 0.82 / 0.85 | 0.79 / 0.92 / 0.94 | 0.97 / 0.99 / 0.99 |

With upper bounds (E0), 35/90 random schedules have an estimated precision below 0.01, which removes the precision ranking among them.


## Table G: breakdown of the gap (mean measured − estimated)

E0: upper bounds + reference labels (optimizer). E1: point estimates + reference labels. E2: point estimates + ground-truth labels on the sample. Positive = measured above the estimate. The drop from one row to the next is the part of the gap explained by that step.

| Step | Group | Precision gap | Recall gap | Cost ratio (median meas/est, LLM schedules) | Precision MAE | Recall MAE |
|---|---|---|---|---|---|---|
| E0 | All selected | +0.152 | +0.368 | 1.04 | 0.176 | 0.369 |
| E1 | All selected | -0.088 | +0.052 | 1.01 | 0.099 | 0.094 |
| E2 | All selected | -0.030 | +0.021 | 1.01 | 0.075 | 0.086 |
| E0 | STL-10 | +0.143 | +0.297 | 1.00 | 0.165 | 0.297 |
| E1 | STL-10 | -0.073 | +0.087 | 1.00 | 0.076 | 0.102 |
| E2 | STL-10 | -0.007 | -0.022 | 1.00 | 0.053 | 0.037 |
| E0 | COCO | +0.166 | +0.365 | 1.14 | 0.171 | 0.366 |
| E1 | COCO | -0.051 | +0.040 | 1.00 | 0.067 | 0.109 |
| E2 | COCO | -0.042 | +0.022 | 1.00 | 0.062 | 0.085 |
| E0 | FSC-147 | +0.147 | +0.448 | 1.06 | 0.194 | 0.450 |
| E1 | FSC-147 | -0.142 | +0.026 | 1.01 | 0.159 | 0.069 |
| E2 | FSC-147 | -0.043 | +0.066 | 1.01 | 0.112 | 0.139 |
| E0 | Random (COCO) | +0.374 | +0.339 | 1.04 | 0.374 | 0.339 |
| E1 | Random (COCO) | -0.077 | +0.040 | 1.02 | 0.120 | 0.089 |
| E2 | Random (COCO) | -0.084 | +0.005 | 1.02 | 0.119 | 0.077 |

Selectivity: the reference-label estimate π̂ exceeds the true selectivity of the 900 unprofiled images on 21/27 queries (mean π̂ 0.221 vs. mean true π 0.194).

Precision violations (measured < estimated): 21; on queries with π̂ > π: 20.

Recall violations: COCO Q9, COCO Q9, FSC-147 Q9.


## Appendix: all selected schedules

| Dataset | Q | Selected by | Schedule type | Est. P / R / $ | Meas. P / R / $ |
|---|---|---|---|---|---|
| STL-10 | Q1 | B | Repeated LLM | 0.26 / 0.70 / 0.016 | 0.97 / 0.91 / 0.016 |
| STL-10 | Q1 | C | Single embedding | 0.28 / 0.45 / 0.000 | 0.77 / 1.00 / 0.000 |
| STL-10 | Q1 | P | Repeated LLM | 0.60 / 0.20 / 0.016 | 0.98 / 0.90 / 0.016 |
| STL-10 | Q1 | R | Emb–LLM pair (OR) | 0.09 / 0.80 / 0.000 | 0.11 / 1.00 / 0.001 |
| STL-10 | Q2 | C | Single embedding | 0.26 / 0.35 / 0.000 | 0.42 / 1.00 / 0.000 |
| STL-10 | Q2 | P | Repeated LLM | 0.43 / 0.06 / 0.199 | 0.96 / 0.92 / 0.199 |
| STL-10 | Q2 | R,B | Emb–LLM pair (OR) | 0.16 / 0.79 / 0.001 | 0.11 / 1.00 / 0.001 |
| STL-10 | Q3 | B | Single embedding | 0.26 / 0.70 / 0.000 | 0.24 / 1.00 / 0.000 |
| STL-10 | Q3 | C | Single embedding | 0.28 / 0.59 / 0.000 | 0.31 / 1.00 / 0.000 |
| STL-10 | Q3 | P | Emb–LLM pair (AND) | 0.30 / 0.17 / 0.007 | 0.69 / 0.91 / 0.006 |
| STL-10 | Q3 | R | Emb–LLM pair (OR) | 0.14 / 0.79 / 0.001 | 0.12 / 1.00 / 0.002 |
| STL-10 | Q4 | B | Emb–LLM pair (OR) | 0.35 / 0.81 / 0.004 | 0.34 / 1.00 / 0.004 |
| STL-10 | Q4 | C | Single embedding | 0.48 / 0.41 / 0.000 | 0.78 / 0.96 / 0.000 |
| STL-10 | Q4 | P | Emb–LLM pair (AND) | 0.65 / 0.15 / 0.002 | 0.92 / 0.67 / 0.003 |
| STL-10 | Q4 | R | Emb–LLM pair (OR) | 0.25 / 0.86 / 0.001 | 0.22 / 1.00 / 0.001 |
| STL-10 | Q5 | B | Repeated LLM | 0.40 / 0.91 / 0.071 | 0.62 / 0.98 / 0.071 |
| STL-10 | Q5 | C | Single embedding | 0.45 / 0.48 / 0.000 | 0.89 / 0.92 / 0.000 |
| STL-10 | Q5 | P | Repeated LLM | 0.86 / 0.49 / 0.788 | 0.99 / 0.95 / 0.788 |
| STL-10 | Q5 | R | Emb–LLM pair (OR) | 0.22 / 0.92 / 0.002 | 0.22 / 1.00 / 0.005 |
| STL-10 | Q6 | B,P | Repeated LLM | 0.90 / 0.57 / 0.018 | 0.95 / 0.89 / 0.019 |
| STL-10 | Q6 | C | Single embedding | 0.57 / 0.56 / 0.000 | 1.00 / 0.83 / 0.000 |
| STL-10 | Q6 | R | Emb–LLM pair (OR) | 0.24 / 0.94 / 0.001 | 0.21 / 1.00 / 0.001 |
| STL-10 | Q7 | B | LLM–LLM pair (OR) | 0.68 / 0.91 / 0.021 | 0.76 / 0.99 / 0.022 |
| STL-10 | Q7 | C | Single embedding | 0.51 / 0.64 / 0.000 | 0.47 / 0.90 / 0.000 |
| STL-10 | Q7 | P | Repeated LLM | 0.93 / 0.51 / 0.038 | 0.81 / 0.87 / 0.038 |
| STL-10 | Q7 | R | Emb–LLM pair (OR) | 0.40 / 0.95 / 0.003 | 0.32 / 1.00 / 0.004 |
| STL-10 | Q8 | B | Repeated LLM | 0.72 / 0.89 / 0.019 | 0.96 / 0.90 / 0.021 |
| STL-10 | Q8 | C | Single embedding | 0.69 / 0.69 / 0.000 | 0.83 / 0.91 / 0.000 |
| STL-10 | Q8 | P | Repeated LLM | 0.93 / 0.50 / 0.788 | 0.99 / 1.00 / 0.788 |
| STL-10 | Q8 | R | Emb–LLM pair (OR) | 0.49 / 0.95 / 0.003 | 0.53 / 1.00 / 0.001 |
| STL-10 | Q9 | B | LLM–LLM pair (OR) | 0.94 / 0.96 / 0.013 | 0.97 / 1.00 / 0.012 |
| STL-10 | Q9 | C | Single embedding | 0.89 / 0.82 / 0.000 | 0.89 / 0.95 / 0.000 |
| STL-10 | Q9 | P | Repeated LLM | 0.98 / 0.76 / 0.787 | 1.00 / 1.00 / 0.787 |
| STL-10 | Q9 | R | Repeated LLM | 0.94 / 0.98 / 0.787 | 1.00 / 1.00 / 0.787 |
| COCO | Q1 | B | Emb–LLM pair (OR) | 0.05 / 0.65 / 0.002 | 0.04 / 1.00 / 0.003 |
| COCO | Q1 | C | Single embedding | 0.06 / 0.25 / 0.000 | 0.13 / 0.83 / 0.000 |
| COCO | Q1 | P | Repeated LLM | 0.20 / 0.06 / 0.787 | 0.96 / 0.86 / 0.787 |
| COCO | Q1 | R | Emb–LLM pair (OR) | 0.05 / 0.65 / 0.001 | 0.03 / 1.00 / 0.001 |
| COCO | Q2 | C | Single embedding | 0.20 / 0.39 / 0.000 | 0.26 / 0.53 / 0.000 |
| COCO | Q2 | P | Repeated LLM | 0.72 / 0.28 / 0.787 | 0.74 / 0.50 / 0.787 |
| COCO | Q2 | R,B | Emb–LLM pair (OR) | 0.12 / 0.85 / 0.018 | 0.12 / 0.98 / 0.051 |
| COCO | Q3 | B | Emb–LLM pair (OR) | 0.02 / 0.47 / 0.001 | 0.04 / 0.97 / 0.002 |
| COCO | Q3 | C | Single embedding | 0.03 / 0.14 / 0.000 | 0.27 / 0.82 / 0.000 |
| COCO | Q3 | P | Repeated LLM | 0.05 / 0.02 / 0.368 | 0.97 / 0.91 / 0.383 |
| COCO | Q3 | R | Emb–LLM pair (OR) | 0.02 / 0.47 / 0.000 | 0.04 / 1.00 / 0.001 |
| COCO | Q4 | B | Emb–LLM pair (OR) | 0.08 / 0.73 / 0.002 | 0.08 / 1.00 / 0.003 |
| COCO | Q4 | C | Single embedding | 0.08 / 0.21 / 0.000 | 0.31 / 0.93 / 0.000 |
| COCO | Q4 | P | Repeated LLM | 0.23 / 0.05 / 0.788 | 1.00 / 0.87 / 0.788 |
| COCO | Q4 | R | Emb–LLM pair (OR) | 0.08 / 0.73 / 0.001 | 0.07 / 1.00 / 0.002 |
| COCO | Q5 | B,P | LLM–LLM pair (AND) | 0.69 / 0.26 / 0.256 | 0.95 / 0.35 / 0.224 |
| COCO | Q5 | C | Single embedding | 0.17 / 0.35 / 0.000 | 0.35 / 0.59 / 0.000 |
| COCO | Q5 | R | Emb–LLM pair (OR) | 0.11 / 0.83 / 0.008 | 0.14 / 0.98 / 0.027 |
| COCO | Q6 | B | Emb–LLM pair (OR) | 0.14 / 0.79 / 0.025 | 0.17 / 0.99 / 0.040 |
| COCO | Q6 | C | Single embedding | 0.13 / 0.63 / 0.000 | 0.19 / 0.95 / 0.000 |
| COCO | Q6 | P | Repeated LLM | 0.34 / 0.10 / 0.371 | 0.63 / 0.75 / 0.387 |
| COCO | Q6 | R | Emb–LLM pair (OR) | 0.13 / 0.79 / 0.009 | 0.15 / 1.00 / 0.014 |
| COCO | Q7 | C | Single embedding | 0.29 / 0.42 / 0.000 | 0.48 / 0.66 / 0.000 |
| COCO | Q7 | P | Repeated LLM | 0.70 / 0.17 / 0.370 | 0.97 / 0.66 / 0.385 |
| COCO | Q7 | R,B | Emb–LLM pair (OR) | 0.21 / 0.85 / 0.011 | 0.23 / 0.99 / 0.017 |
| COCO | Q8 | B | LLM–LLM pair (AND) | 0.76 / 0.40 / 0.263 | 0.94 / 0.97 / 0.246 |
| COCO | Q8 | C | Single embedding | 0.24 / 0.46 / 0.000 | 0.51 / 0.78 / 0.000 |
| COCO | Q8 | P | Repeated LLM | 0.77 / 0.36 / 0.370 | 0.93 / 0.96 / 0.385 |
| COCO | Q8 | R | Emb–LLM pair (OR) | 0.13 / 0.89 / 0.018 | 0.14 / 1.00 / 0.032 |
| COCO | Q9 | B | Repeated LLM | 0.48 / 0.94 / 0.025 | 0.63 / 0.93 / 0.026 |
| COCO | Q9 | C | Single embedding | 0.35 / 0.76 / 0.000 | 0.47 / 0.97 / 0.000 |
| COCO | Q9 | P | Repeated LLM | 0.85 / 0.62 / 0.787 | 0.80 / 0.92 / 0.787 |
| COCO | Q9 | R | Repeated LLM | 0.45 / 0.96 / 0.020 | 0.65 / 0.95 / 0.022 |
| FSC-147 | Q1 | B,P | Emb–LLM pair (AND) | 0.56 / 0.32 / 0.018 | 0.43 / 0.62 / 0.015 |
| FSC-147 | Q1 | C | Single embedding | 0.25 / 0.57 / 0.000 | 0.31 / 0.98 / 0.000 |
| FSC-147 | Q1 | R | Emb–LLM pair (OR) | 0.07 / 0.81 / 0.003 | 0.05 / 1.00 / 0.012 |
| FSC-147 | Q2 | C,R,B,P | Single embedding | 0.00 / 0.00 / 0.000 | 0.72 / 0.82 / 0.000 |
| FSC-147 | Q3 | B | Emb–LLM pair (OR) | 0.08 / 0.59 / 0.006 | 0.22 / 1.00 / 0.007 |
| FSC-147 | Q3 | C | Single embedding | 0.08 / 0.45 / 0.000 | 0.23 / 1.00 / 0.000 |
| FSC-147 | Q3 | P | LLM–LLM pair (AND) | 0.18 / 0.06 / 0.119 | 0.96 / 0.78 / 0.108 |
| FSC-147 | Q3 | R | Emb–LLM pair (OR) | 0.03 / 0.59 / 0.000 | 0.04 / 1.00 / 0.001 |
| FSC-147 | Q4 | B | Emb–LLM pair (OR) | 0.23 / 0.73 / 0.013 | 0.27 / 0.98 / 0.015 |
| FSC-147 | Q4 | C | Single embedding | 0.28 / 0.58 / 0.000 | 0.31 / 0.98 / 0.000 |
| FSC-147 | Q4 | P | Emb–LLM pair (AND) | 0.49 / 0.21 / 0.039 | 0.57 / 0.93 / 0.032 |
| FSC-147 | Q4 | R | Emb–LLM pair (OR) | 0.10 / 0.78 / 0.001 | 0.07 / 1.00 / 0.002 |
| FSC-147 | Q5 | B | Repeated LLM | 0.06 / 0.50 / 0.290 | 0.79 / 1.00 / 0.292 |
| FSC-147 | Q5 | C | Single embedding | 0.03 / 0.29 / 0.000 | 0.24 / 0.98 / 0.000 |
| FSC-147 | Q5 | P | Repeated LLM | 0.15 / 0.09 / 0.290 | 0.89 / 1.00 / 0.292 |
| FSC-147 | Q5 | R | Emb–LLM pair (OR) | 0.02 / 0.50 / 0.001 | 0.07 / 1.00 / 0.006 |
| FSC-147 | Q6 | B | Repeated LLM | 0.41 / 0.79 / 0.291 | 0.31 / 1.00 / 0.293 |
| FSC-147 | Q6 | C | Single embedding | 0.33 / 0.40 / 0.000 | 0.36 / 0.95 / 0.000 |
| FSC-147 | Q6 | P | Repeated LLM | 0.75 / 0.29 / 0.291 | 0.37 / 1.00 / 0.293 |
| FSC-147 | Q6 | R | Emb–LLM pair (OR) | 0.19 / 0.88 / 0.008 | 0.11 / 1.00 / 0.015 |
| FSC-147 | Q7 | B | Emb–LLM pair (OR) | 0.21 / 0.69 / 0.106 | 0.47 / 1.00 / 0.114 |
| FSC-147 | Q7 | C | Single embedding | 0.21 / 0.48 / 0.000 | 0.49 / 1.00 / 0.000 |
| FSC-147 | Q7 | P | Repeated LLM | 0.52 / 0.16 / 0.292 | 0.89 / 0.62 / 0.294 |
| FSC-147 | Q7 | R | Emb–LLM pair (OR) | 0.09 / 0.74 / 0.008 | 0.11 / 1.00 / 0.014 |
| FSC-147 | Q8 | B,P | Emb–LLM pair (OR) | 0.01 / 0.25 / 0.080 | 0.13 / 1.00 / 0.085 |
| FSC-147 | Q8 | C | Single embedding | 0.01 / 0.13 / 0.000 | 0.14 / 1.00 / 0.000 |
| FSC-147 | Q8 | R | Emb–LLM pair (OR) | 0.01 / 0.25 / 0.002 | 0.02 / 1.00 / 0.011 |
| FSC-147 | Q9 | B | Repeated LLM | 0.86 / 0.97 / 0.021 | 0.98 / 0.94 / 0.022 |
| FSC-147 | Q9 | C | Single embedding | 0.81 / 0.82 / 0.000 | 0.85 / 0.97 / 0.000 |
| FSC-147 | Q9 | P | Repeated LLM | 0.94 / 0.75 / 0.787 | 1.00 / 1.00 / 0.787 |
| FSC-147 | Q9 | R | Repeated LLM | 0.87 / 0.98 / 0.787 | 0.99 / 1.00 / 0.787 |
