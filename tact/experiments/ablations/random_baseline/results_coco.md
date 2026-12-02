# Experiment 1 results: random schedule baseline (COCO)

90 random draws (9 queries × 10); 0 reused an existing execution.

Total execution cost of the random draws: $6.03


## Table A: average results (9 queries)

Random: mean of per-query means; ± is the standard deviation over all draws. TACT: mean over the 9 queries.

| System | Precision | Recall | F1 | Exec. cost mean / median ($) |
|---|---|---|---|---|
| Random (R-Uniform, 10 draws/query) | 0.52 ± 0.26 | 0.64 ± 0.29 | 0.47 ± 0.20 | 0.067 / 0.016 |
| Random (K = 1 view, draw 0) | 0.46 ± 0.25 | 0.65 ± 0.28 | 0.44 ± 0.19 | 0.048 / 0.015 |
| TACT-P | 0.87 | 0.78 | 0.81 | 0.546 / 0.387 |
| TACT-R | 0.19 | 0.99 | 0.28 | 0.019 / 0.017 |
| TACT-C | 0.36 | 0.81 | 0.48 | 0.000 / 0.000 |
| TACT-B | 0.37 | 0.92 | 0.40 | 0.068 / 0.026 |

## Table B: measured weighted score per weight setting

Score = w_p·Prec + w_r·Rec + w_c·(1 − Cost/Cost_max(q)), weights normalized; Cost_max(q) = max estimated candidate cost (900 images). Win rate = share of draws with score ≤ TACT's. Sign test: one-sided exact binomial over the 9 queries (TACT score > mean random score).

| Weights | TACT score | Random score (μ ± σ) | Gap | Mean win rate | Queries TACT > random mean | Sign test p | K = 1 view: TACT wins |
|---|---|---|---|---|---|---|---|
| Precision (1, 0, 0) | 0.874 | 0.518 ± 0.257 | +0.356 | 88% | 9/9 | 0.002 | 8/9 |
| Recall (0, 1, 0) | 0.991 | 0.636 ± 0.292 | +0.355 | 96% | 9/9 | 0.002 | 8/9 |
| Cost (0, 0, 1) | 1.000 | 0.915 ± 0.169 | +0.085 | 100% | 9/9 | 0.002 | 9/9 |
| Balanced (0.5, 0.5, 0.2) | 0.687 | 0.633 ± 0.104 | +0.054 | 71% | 7/9 | 0.090 | 7/9 |

## Per-query detail

| Query | Predicate | Random F1 (mean, min–max) | Random cost mean ($) | P: TACT score / random mean / win rate | R: TACT score / random mean / win rate | C: TACT score / random mean / win rate | B: TACT score / random mean / win rate |
|---|---|---|---|---|---|---|---|
| Q1 | a dog | 0.40 (0.08–0.63) | 0.019 | 0.91 / 0.44 / 100% | 1.00 / 0.59 / 100% | 1.00 / 0.98 / 100% | 0.60 / 0.59 / 60% |
| Q2 | a car | 0.30 (0.23–0.42) | 0.011 | 0.77 / 0.49 / 80% | 0.98 / 0.42 / 100% | 1.00 / 0.99 / 100% | 0.62 / 0.54 / 100% |
| Q3 | a pizza | 0.52 (0.08–0.94) | 0.133 | 0.94 / 0.52 / 70% | 1.00 / 0.82 / 100% | 1.00 / 0.83 / 100% | 0.59 / 0.70 / 0% |
| Q4 | a cat or a dog | 0.48 (0.15–0.77) | 0.124 | 0.95 / 0.40 / 100% | 1.00 / 0.84 / 100% | 1.00 / 0.84 / 100% | 0.62 / 0.66 / 40% |
| Q5 | a car or a truck | 0.39 (0.27–0.62) | 0.041 | 0.96 / 0.42 / 90% | 0.98 / 0.65 / 100% | 1.00 / 0.95 / 100% | 0.69 / 0.61 / 100% |
| Q6 | a dining table or a sports ball | 0.39 (0.17–0.68) | 0.066 | 0.62 / 0.53 / 70% | 1.00 / 0.41 / 100% | 1.00 / 0.92 / 100% | 0.65 / 0.54 / 90% |
| Q7 | a vehicle and no motorcycle | 0.57 (0.28–0.83) | 0.097 | 0.95 / 0.63 / 100% | 0.99 / 0.58 / 100% | 1.00 / 0.88 / 100% | 0.68 / 0.65 / 60% |
| Q8 | an animal and no person | 0.56 (0.26–0.82) | 0.090 | 0.93 / 0.62 / 80% | 1.00 / 0.71 / 100% | 1.00 / 0.89 / 100% | 0.91 / 0.70 / 100% |
| Q9 | no person | 0.59 (0.31–0.75) | 0.020 | 0.81 / 0.61 / 100% | 0.96 / 0.71 / 60% | 1.00 / 0.97 / 100% | 0.82 / 0.71 / 90% |

## Random draws by schedule type

| Type | Draws | Precision | Recall | F1 | Cost mean ($) |
|---|---|---|---|---|---|
| Emb–LLM pair (AND) | 31 | 0.68 | 0.42 | 0.47 | 0.041 |
| Emb–LLM pair (OR) | 29 | 0.30 | 0.86 | 0.40 | 0.057 |
| LLM–LLM pair (OR) | 11 | 0.55 | 0.84 | 0.65 | 0.171 |
| LLM–LLM pair (AND) | 8 | 0.76 | 0.43 | 0.54 | 0.031 |
| Repeated LLM | 4 | 0.52 | 0.66 | 0.56 | 0.228 |
| Repeated embedding | 3 | 0.27 | 0.72 | 0.28 | 0.000 |
| Single embedding | 3 | 0.38 | 0.43 | 0.30 | 0.000 |
| Single LLM | 1 | 0.58 | 0.50 | 0.54 | 0.044 |

Cost estimate check: estimated total $5.93, measured total $6.03; median measured/estimated ratio over 84 LLM draws: 1.04.

