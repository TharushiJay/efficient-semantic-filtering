# Experiment 2 results: best single operator vs. pipeline

108 selections (3 datasets × 9 queries × 4 weight settings). 50 distinct single-operator schedules were executed for this experiment.

Ranker reproduces 104/108 stored selections (differences are exact ties on FSC-147 Q2; all are single embedding operators either way).


## Table C: pipeline usage

Pipelines (repeated operators or pairs): **77/108 (71%)**. Pairs of two different operators only: 47/108 (44%).

| Selected schedule type | Count |
|---|---|
| Emb-LLM pair (OR) | 36 |
| Single embedding | 31 |
| Repeated LLM (AND) | 20 |
| Repeated LLM (OR) | 10 |
| Emb-LLM pair (AND) | 5 |
| LLM-LLM pair (AND) | 4 |
| LLM-LLM pair (OR) | 2 |

| Dataset | Precision | Recall | Cost | Balanced | All |
|---|---|---|---|---|---|
| STL-10 | 9/9 | 9/9 | 0/9 | 8/9 | 26/36 |
| COCO | 9/9 | 9/9 | 0/9 | 9/9 | 27/36 |
| FSC-147 | 8/9 | 8/9 | 0/9 | 8/9 | 24/36 |
| All | 26/27 | 26/27 | 0/27 | 25/27 | 77/108 |

## Table D: pipeline vs. best single operator (measured)

Only cases where TACT selected a pipeline (in the other cases both sides are the same schedule). P / R / F1 on all 1,000 images against the ground truth; $ is execution cost on 900 images. Score = measured weighted score (same definition as Experiment 1). Wins / losses count the score; ties are excluded from the sign test. Target gain is the pipeline minus single difference in precision (P), recall (R), or F1 (B).

| Dataset | Weights | Cases | Pipeline P / R / F1 / $ | Best single P / R / F1 / $ | Pipeline wins–ties–losses | Mean score gain | Target gain | Extra $ per query | Sign test p |
|---|---|---|---|---|---|---|---|---|---|
| STL-10 | Precision | 9 | 0.90 / 0.91 / 0.90 / 0.294 | 0.84 / 0.96 / 0.87 / 0.146 | 6–1–2 | +0.060 | +0.06 (precision) | +0.147 | 0.145 |
| STL-10 | Recall | 9 | 0.33 / 1.00 / 0.45 / 0.089 | 0.43 / 1.00 / 0.55 / 0.044 | 1–8–0 | +0.001 | +0.00 (recall) | +0.045 | 0.5 |
| STL-10 | Balanced | 8 | 0.71 / 0.96 / 0.77 / 0.021 | 0.72 / 0.94 / 0.77 / 0.012 | 5–0–3 | +0.007 | +0.00 (f1) | +0.009 | 0.363 |
| COCO | Precision | 9 | 0.87 / 0.78 / 0.81 / 0.546 | 0.86 / 0.81 / 0.82 / 0.282 | 5–3–1 | +0.014 | +0.01 (precision) | +0.264 | 0.109 |
| COCO | Recall | 9 | 0.19 / 0.99 / 0.28 / 0.019 | 0.20 / 0.98 / 0.30 / 0.001 | 7–2–0 | +0.013 | +0.01 (recall) | +0.017 | 0.00781 |
| COCO | Balanced | 9 | 0.37 / 0.92 / 0.40 / 0.068 | 0.46 / 0.88 / 0.48 / 0.066 | 2–0–7 | -0.024 | -0.08 (f1) | +0.003 | 0.98 |
| FSC-147 | Precision | 8 | 0.65 / 0.88 / 0.69 / 0.238 | 0.55 / 0.94 / 0.64 / 0.117 | 7–0–1 | +0.099 | +0.10 (precision) | +0.122 | 0.0352 |
| FSC-147 | Recall | 8 | 0.19 / 1.00 / 0.24 / 0.106 | 0.29 / 0.99 / 0.39 / 0.049 | 4–4–0 | +0.006 | +0.01 (recall) | +0.057 | 0.0625 |
| FSC-147 | Balanced | 8 | 0.46 / 0.95 / 0.57 / 0.105 | 0.47 / 0.99 / 0.59 / 0.038 | 1–0–7 | -0.035 | -0.02 (f1) | +0.067 | 0.996 |
| All | Precision | 26 | 0.81 / 0.86 / 0.80 / 0.364 | 0.76 / 0.90 / 0.78 / 0.184 | 18–4–4 | +0.056 | +0.06 (precision) | +0.180 | 0.00217 |
| All | Recall | 26 | 0.24 / 1.00 / 0.33 / 0.070 | 0.31 / 0.99 / 0.42 / 0.031 | 12–14–0 | +0.007 | +0.01 (recall) | +0.039 | 0.000244 |
| All | Balanced | 25 | 0.51 / 0.94 / 0.57 / 0.065 | 0.55 / 0.93 / 0.61 / 0.039 | 8–0–17 | -0.017 | -0.03 (f1) | +0.025 | 0.978 |
| All | All | 77 | 0.52 / 0.93 / 0.57 / 0.168 | 0.54 / 0.94 / 0.60 / 0.085 | 38–18–21 | +0.016 | – | +0.082 | 0.0182 |

## Per-case detail (pipeline cases)

| Dataset | Q | Weights | Pipeline | Best single op | Pipeline P / R / F1 / $ | Single P / R / F1 / $ | Score pipe vs single |
|---|---|---|---|---|---|---|---|
| STL-10 | Q1 | P | gpt-4.1-mini@5x5 (x2 AND) | gpt-4.1-mini@5x5 | 0.96 / 0.91 / 0.93 / 0.016 | 0.96 / 0.89 / 0.92 / 0.008 | 0.96 vs 0.96 |
| STL-10 | Q1 | R | embedding@p90 OR gpt-4.1-mini@5x5 | embedding@p60 | 0.12 / 1.00 / 0.22 / 0.001 | 0.17 / 1.00 / 0.30 / 0.000 | 1.00 vs 1.00 |
| STL-10 | Q1 | B | gpt-4.1-mini@5x5 (x2 OR) | gpt-4.1-mini@5x5 | 0.95 / 0.92 / 0.93 / 0.016 | 0.96 / 0.89 / 0.92 / 0.008 | 0.94 vs 0.94 |
| STL-10 | Q2 | P | gpt-4o-mini@2x2 (x2 AND) | gpt-4o-mini@2x2 | 0.87 / 0.93 / 0.90 / 0.199 | 0.84 / 0.96 / 0.90 / 0.100 | 0.87 vs 0.84 |
| STL-10 | Q2 | R | embedding@p95 OR gpt-4.1-mini@2x2 | embedding@p95 | 0.12 / 1.00 / 0.21 / 0.001 | 0.12 / 1.00 / 0.21 / 0.000 | 1.00 vs 1.00 |
| STL-10 | Q2 | B | embedding@p95 OR gpt-4.1-mini@2x2 | embedding@p70 | 0.12 / 1.00 / 0.21 / 0.001 | 0.15 / 1.00 / 0.26 / 0.000 | 0.63 vs 0.65 |
| STL-10 | Q3 | P | embedding@p30 AND gpt-4.1-mini@2x2 | embedding@p30 | 0.65 / 0.91 / 0.76 / 0.006 | 0.31 / 1.00 / 0.48 / 0.000 | 0.65 vs 0.31 |
| STL-10 | Q3 | R | embedding@p90 OR gpt-4.1-mini@2x2 | embedding@p40 | 0.12 / 1.00 / 0.22 / 0.002 | 0.25 / 1.00 / 0.40 / 0.000 | 1.00 vs 1.00 |
| STL-10 | Q4 | P | embedding@p20 AND gpt-4.1-mini@4x4 | embedding@p20 | 0.84 / 0.69 / 0.76 / 0.003 | 0.75 / 0.96 / 0.84 / 0.000 | 0.84 vs 0.75 |
| STL-10 | Q4 | R | embedding@p90 OR gpt-4.1-mini@4x4 | embedding@p90 | 0.23 / 1.00 / 0.38 / 0.001 | 0.23 / 1.00 / 0.38 / 0.000 | 1.00 vs 1.00 |
| STL-10 | Q4 | B | embedding@p50 OR gpt-4.1-mini@4x4 | embedding@p50 | 0.35 / 1.00 / 0.52 / 0.004 | 0.36 / 1.00 / 0.53 / 0.000 | 0.73 vs 0.73 |
| STL-10 | Q5 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 0.98 / 0.96 / 0.97 / 0.788 | 0.98 / 0.99 / 0.99 / 0.394 | 0.98 vs 0.98 |
| STL-10 | Q5 | R | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p50 | 0.24 / 1.00 / 0.39 / 0.005 | 0.40 / 1.00 / 0.57 / 0.000 | 1.00 vs 1.00 |
| STL-10 | Q5 | B | gpt-4.1-mini@1x1 (x2 OR) | gpt-4.1-mini@1x1 | 0.64 / 0.98 / 0.78 / 0.071 | 0.68 / 0.96 / 0.80 / 0.036 | 0.83 vs 0.84 |
| STL-10 | Q6 | P | gpt-4.1-mini@4x4 (x2 AND) | gpt-4.1-mini@4x4 | 0.96 / 0.91 / 0.93 / 0.019 | 0.90 / 0.92 / 0.91 / 0.010 | 0.96 vs 0.90 |
| STL-10 | Q6 | R | embedding@p90 OR gpt-4.1-mini@4x4 | embedding@p30 | 0.24 / 1.00 / 0.38 / 0.001 | 0.74 / 1.00 / 0.85 / 0.000 | 1.00 vs 1.00 |
| STL-10 | Q6 | B | gpt-4.1-mini@4x4 (x2 AND) | gpt-4.1-mini@4x4 | 0.96 / 0.91 / 0.93 / 0.019 | 0.90 / 0.92 / 0.91 / 0.010 | 0.94 vs 0.92 |
| STL-10 | Q7 | P | gpt-4.1-mini@2x2 (x2 AND) | gpt-4.1-mini@2x2 | 0.82 / 0.89 / 0.85 / 0.038 | 0.79 / 0.91 / 0.84 / 0.019 | 0.82 vs 0.79 |
| STL-10 | Q7 | R | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p80 | 0.35 / 1.00 / 0.52 / 0.004 | 0.39 / 0.99 / 0.56 / 0.000 | 1.00 vs 0.99 |
| STL-10 | Q7 | B | gpt-4.1-mini@2x2 OR gpt-4.1-mini@5x5 | gpt-4.1-mini@2x2 | 0.78 / 0.99 / 0.87 / 0.022 | 0.79 / 0.91 / 0.84 / 0.019 | 0.90 vs 0.87 |
| STL-10 | Q8 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 0.98 / 1.00 / 0.99 / 0.788 | 0.98 / 1.00 / 0.99 / 0.394 | 0.98 vs 0.98 |
| STL-10 | Q8 | R | embedding@p95 OR gpt-4.1-mini@1x1 | embedding@p90 | 0.55 / 1.00 / 0.71 / 0.001 | 0.56 / 1.00 / 0.72 / 0.000 | 1.00 vs 1.00 |
| STL-10 | Q8 | B | gpt-4.1-mini@4x4 (x2 OR) | gpt-4.1-mini@4x4 | 0.95 / 0.91 / 0.93 / 0.021 | 0.94 / 0.88 / 0.91 / 0.010 | 0.94 vs 0.92 |
| STL-10 | Q9 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 1.00 / 1.00 / 1.00 / 0.787 | 1.00 / 1.00 / 1.00 / 0.394 | 1.00 vs 1.00 |
| STL-10 | Q9 | R | gpt-4o-mini@1x1 (x2 OR) | gpt-4o-mini@1x1 | 1.00 / 1.00 / 1.00 / 0.787 | 1.00 / 1.00 / 1.00 / 0.394 | 1.00 vs 1.00 |
| STL-10 | Q9 | B | gpt-4.1-mini@4x4 OR gpt-4.1-mini@5x5 | gpt-4.1-mini@5x5 | 0.98 / 1.00 / 0.99 / 0.012 | 0.99 / 0.93 / 0.96 / 0.010 | 0.99 vs 0.97 |
| COCO | Q1 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 0.91 / 0.88 / 0.90 / 0.787 | 0.91 / 0.88 / 0.90 / 0.394 | 0.91 vs 0.91 |
| COCO | Q1 | R | embedding@p90 OR gpt-4.1-mini@2x2 | embedding@p80 | 0.04 / 1.00 / 0.08 / 0.001 | 0.04 / 1.00 / 0.09 / 0.000 | 1.00 vs 1.00 |
| COCO | Q1 | B | embedding@p80 OR gpt-4.1-mini@2x2 | embedding@p80 | 0.04 / 1.00 / 0.08 / 0.003 | 0.04 / 1.00 / 0.09 / 0.000 | 0.60 vs 0.60 |
| COCO | Q2 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 0.77 / 0.56 / 0.65 / 0.787 | 0.77 / 0.58 / 0.66 / 0.394 | 0.77 vs 0.77 |
| COCO | Q2 | R | embedding@p90 OR gpt-4o-mini@1x1 | embedding@p90 | 0.13 / 0.98 / 0.24 / 0.051 | 0.13 / 0.97 / 0.23 / 0.000 | 0.98 vs 0.97 |
| COCO | Q2 | B | embedding@p90 OR gpt-4o-mini@1x1 | gpt-4.1-mini@1x1 | 0.13 / 0.98 / 0.24 / 0.051 | 0.88 / 0.67 / 0.76 / 0.192 | 0.62 vs 0.77 |
| COCO | Q3 | P | gpt-4.1-mini@1x1 (x2 AND) | gpt-4.1-mini@1x1 | 0.94 / 0.92 / 0.93 / 0.383 | 0.94 / 0.92 / 0.93 / 0.192 | 0.94 vs 0.94 |
| COCO | Q3 | R | embedding@p90 OR gpt-4.1-mini@3x3 | embedding@p80 | 0.04 / 1.00 / 0.08 / 0.001 | 0.05 / 0.97 / 0.09 / 0.000 | 1.00 vs 0.97 |
| COCO | Q3 | B | embedding@p80 OR gpt-4.1-mini@3x3 | embedding@p80 | 0.05 / 0.97 / 0.09 / 0.002 | 0.05 / 0.97 / 0.09 / 0.000 | 0.59 vs 0.59 |
| COCO | Q4 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 0.95 / 0.88 / 0.92 / 0.788 | 0.95 / 0.93 / 0.94 / 0.394 | 0.95 vs 0.95 |
| COCO | Q4 | R | embedding@p90 OR gpt-4.1-mini@2x2 | embedding@p80 | 0.08 / 1.00 / 0.15 / 0.002 | 0.09 / 1.00 / 0.16 / 0.000 | 1.00 vs 1.00 |
| COCO | Q4 | B | embedding@p80 OR gpt-4.1-mini@2x2 | embedding@p80 | 0.09 / 1.00 / 0.16 / 0.003 | 0.09 / 1.00 / 0.16 / 0.000 | 0.62 vs 0.62 |
| COCO | Q5 | P | gpt-4o-mini@1x1 AND gpt-4.1-mini@1x1 | gpt-4.1-mini@1x1 | 0.96 / 0.41 / 0.58 / 0.224 | 0.92 / 0.57 / 0.71 / 0.193 | 0.96 vs 0.92 |
| COCO | Q5 | R | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p80 | 0.16 / 0.98 / 0.27 / 0.027 | 0.17 / 0.95 / 0.28 / 0.000 | 0.98 vs 0.95 |
| COCO | Q5 | B | gpt-4o-mini@1x1 AND gpt-4.1-mini@1x1 | gpt-4.1-mini@1x1 | 0.96 / 0.41 / 0.58 / 0.224 | 0.92 / 0.57 / 0.71 / 0.193 | 0.69 vs 0.75 |
| COCO | Q6 | P | gpt-4.1-mini@1x1 (x2 AND) | gpt-4.1-mini@1x1 | 0.62 / 0.77 / 0.69 / 0.387 | 0.59 / 0.74 / 0.66 / 0.193 | 0.62 vs 0.59 |
| COCO | Q6 | R | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p80 | 0.15 / 1.00 / 0.27 / 0.014 | 0.17 / 0.97 / 0.29 / 0.000 | 1.00 vs 0.97 |
| COCO | Q6 | B | embedding@p80 OR gpt-4.1-mini@1x1 | embedding@p80 | 0.18 / 0.99 / 0.30 / 0.040 | 0.17 / 0.97 / 0.29 / 0.000 | 0.65 vs 0.64 |
| COCO | Q7 | P | gpt-4.1-mini@1x1 (x2 AND) | gpt-4.1-mini@1x1 | 0.95 / 0.69 / 0.80 / 0.385 | 0.92 / 0.74 / 0.82 / 0.193 | 0.95 vs 0.92 |
| COCO | Q7 | R | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p90 | 0.25 / 0.99 / 0.40 / 0.017 | 0.25 / 0.98 / 0.40 / 0.000 | 0.99 vs 0.98 |
| COCO | Q7 | B | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p60 | 0.25 / 0.99 / 0.40 / 0.017 | 0.37 / 0.88 / 0.52 / 0.000 | 0.68 vs 0.69 |
| COCO | Q8 | P | gpt-4.1-mini@1x1 (x2 AND) | gpt-4.1-mini@1x1 | 0.93 / 0.96 / 0.95 / 0.385 | 0.93 / 0.96 / 0.95 / 0.193 | 0.93 vs 0.93 |
| COCO | Q8 | R | embedding@p90 OR gpt-4o-mini@1x1 | embedding@p50 | 0.15 / 1.00 / 0.27 / 0.032 | 0.25 / 0.99 / 0.39 / 0.000 | 1.00 vs 0.99 |
| COCO | Q8 | B | gpt-4o-mini@1x1 AND gpt-4.1-mini@1x1 | gpt-4.1-mini@1x1 | 0.94 / 0.97 / 0.95 / 0.246 | 0.93 / 0.96 / 0.95 / 0.193 | 0.91 vs 0.92 |
| COCO | Q9 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 0.81 / 0.93 / 0.87 / 0.787 | 0.80 / 0.94 / 0.86 / 0.394 | 0.81 vs 0.80 |
| COCO | Q9 | R | gpt-4.1-mini@4x4 (x2 OR) | gpt-4.1-mini@4x4 | 0.67 / 0.96 / 0.79 / 0.022 | 0.68 / 0.96 / 0.80 / 0.011 | 0.96 vs 0.96 |
| COCO | Q9 | B | gpt-4.1-mini@3x3 (x2 OR) | gpt-4.1-mini@3x3 | 0.65 / 0.94 / 0.77 / 0.026 | 0.66 / 0.90 / 0.77 / 0.013 | 0.82 vs 0.82 |
| FSC-147 | Q1 | P | embedding@p10 AND gpt-4o-mini@2x2 | embedding@p10 | 0.44 / 0.65 / 0.53 / 0.015 | 0.32 / 0.98 / 0.49 / 0.000 | 0.44 vs 0.32 |
| FSC-147 | Q1 | R | embedding@p90 OR gpt-4o-mini@2x2 | embedding@p10 | 0.06 / 1.00 / 0.11 / 0.012 | 0.32 / 0.98 / 0.49 / 0.000 | 1.00 vs 0.98 |
| FSC-147 | Q1 | B | embedding@p10 AND gpt-4o-mini@2x2 | embedding@p10 | 0.44 / 0.65 / 0.53 / 0.015 | 0.32 / 0.98 / 0.49 / 0.000 | 0.62 vs 0.71 |
| FSC-147 | Q3 | P | gpt-4.1-mini@1x1 AND gpt-4o-mini@2x2 | gpt-4o-mini@2x2 | 0.90 / 0.80 / 0.85 / 0.108 | 0.54 / 0.80 / 0.64 / 0.100 | 0.90 vs 0.54 |
| FSC-147 | Q3 | R | embedding@p90 OR gpt-4.1-mini@5x5 | embedding@p20 | 0.04 / 1.00 / 0.08 / 0.001 | 0.25 / 1.00 / 0.40 / 0.000 | 1.00 vs 1.00 |
| FSC-147 | Q3 | B | embedding@p20 OR gpt-4.1-mini@5x5 | embedding@p20 | 0.23 / 1.00 / 0.38 / 0.007 | 0.25 / 1.00 / 0.40 / 0.000 | 0.68 vs 0.69 |
| FSC-147 | Q4 | P | embedding@p20 AND gpt-4.1-mini@1x1 | embedding@p20 | 0.58 / 0.94 / 0.72 / 0.032 | 0.33 / 0.98 / 0.50 / 0.000 | 0.58 vs 0.33 |
| FSC-147 | Q4 | R | embedding@p90 OR gpt-4.1-mini@2x2 | embedding@p80 | 0.08 / 1.00 / 0.15 / 0.002 | 0.09 / 1.00 / 0.16 / 0.000 | 1.00 vs 1.00 |
| FSC-147 | Q4 | B | embedding@p20 OR gpt-4.1-mini@2x2 | embedding@p20 | 0.29 / 0.98 / 0.45 / 0.015 | 0.33 / 0.98 / 0.50 / 0.000 | 0.69 vs 0.72 |
| FSC-147 | Q5 | P | gpt-4.1-mini@1x1 (x2 AND) | gpt-4.1-mini@1x1 | 0.88 / 1.00 / 0.93 / 0.292 | 0.86 / 1.00 / 0.93 / 0.146 | 0.88 vs 0.86 |
| FSC-147 | Q5 | R | embedding@p90 OR gpt-4o-mini@3x3 | embedding@p20 | 0.07 / 1.00 / 0.13 / 0.006 | 0.25 / 0.98 / 0.40 / 0.000 | 1.00 vs 0.98 |
| FSC-147 | Q5 | B | gpt-4.1-mini@1x1 (x2 OR) | gpt-4.1-mini@1x1 | 0.79 / 1.00 / 0.88 / 0.292 | 0.86 / 1.00 / 0.93 / 0.146 | 0.85 vs 0.91 |
| FSC-147 | Q6 | P | gpt-4.1-mini@1x1 (x2 AND) | gpt-4.1-mini@1x1 | 0.38 / 1.00 / 0.55 / 0.293 | 0.36 / 1.00 / 0.52 / 0.146 | 0.38 vs 0.36 |
| FSC-147 | Q6 | R | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p90 | 0.12 / 1.00 / 0.21 / 0.015 | 0.12 / 0.99 / 0.21 / 0.000 | 1.00 vs 0.99 |
| FSC-147 | Q6 | B | gpt-4.1-mini@1x1 (x2 OR) | gpt-4.1-mini@1x1 | 0.32 / 1.00 / 0.48 / 0.293 | 0.36 / 1.00 / 0.52 / 0.146 | 0.65 vs 0.70 |
| FSC-147 | Q7 | P | gpt-4.1-mini@1x1 (x2 AND) | gpt-4.1-mini@1x1 | 0.87 / 0.66 / 0.75 / 0.294 | 0.84 / 0.76 / 0.80 / 0.147 | 0.87 vs 0.84 |
| FSC-147 | Q7 | R | embedding@p90 OR gpt-4.1-mini@1x1 | embedding@p90 | 0.12 / 1.00 / 0.22 / 0.014 | 0.12 / 1.00 / 0.22 / 0.000 | 1.00 vs 1.00 |
| FSC-147 | Q7 | B | embedding@p20 OR gpt-4.1-mini@1x1 | embedding@p20 | 0.48 / 1.00 / 0.65 / 0.114 | 0.50 / 1.00 / 0.67 / 0.000 | 0.76 vs 0.79 |
| FSC-147 | Q8 | P | embedding@p10 OR gpt-4o-mini@2x2 | embedding@p10 | 0.13 / 1.00 / 0.22 / 0.085 | 0.14 / 1.00 / 0.24 / 0.000 | 0.13 vs 0.14 |
| FSC-147 | Q8 | R | embedding@p90 OR gpt-4o-mini@2x2 | embedding@p10 | 0.02 / 1.00 / 0.05 / 0.011 | 0.14 / 1.00 / 0.24 / 0.000 | 1.00 vs 1.00 |
| FSC-147 | Q8 | B | embedding@p10 OR gpt-4o-mini@2x2 | embedding@p10 | 0.13 / 1.00 / 0.22 / 0.085 | 0.14 / 1.00 / 0.24 / 0.000 | 0.62 vs 0.64 |
| FSC-147 | Q9 | P | gpt-4o-mini@1x1 (x2 AND) | gpt-4o-mini@1x1 | 1.00 / 1.00 / 1.00 / 0.787 | 1.00 / 1.00 / 1.00 / 0.394 | 1.00 vs 1.00 |
| FSC-147 | Q9 | R | gpt-4o-mini@1x1 (x2 OR) | gpt-4o-mini@1x1 | 0.99 / 1.00 / 0.99 / 0.787 | 1.00 / 1.00 / 1.00 / 0.394 | 1.00 vs 1.00 |
| FSC-147 | Q9 | B | gpt-4.1-mini@4x4 (x2 OR) | gpt-4.1-mini@4x4 | 0.99 / 0.95 / 0.97 / 0.022 | 0.99 / 0.94 / 0.96 / 0.011 | 0.97 vs 0.96 |
