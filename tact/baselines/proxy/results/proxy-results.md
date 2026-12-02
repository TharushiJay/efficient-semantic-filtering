# Proxy results

`gpt-4.1-mini` labeled a 100-image sample (10%, seed 42). A logistic regression on the cached CLIP vectors judged the other images only when its F1 on those labels was at least 0.9. **Decision** is `accepted` when that gate passed, `fallback` when `gpt-4.1-mini` labeled the rest, and `skipped fit` when the sample had fewer than two yes or two no labels. **In-sample F1** is the gate score. Precision, recall, and F1 are against the dataset labels. Cost is the language-model labels this run used, including answers already in the response cache. The JSON files are in this folder (`qN.json` for STL-10, `<dataset>/qN.json` otherwise).

## STL-10

| Predicate | ID | Decision | In-sample F1 | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | an airplane | fallback | 0.6250 | 0.5531 | 0.9802 | 0.7071 | $0.0384 | 41.4 |
| Q2 | a monkey | fallback | 0.5217 | 0.7727 | 0.8333 | 0.8019 | $0.0384 | 39.3 |
| Q3 | a horse | fallback | 0.7187 | 0.4236 | 0.9510 | 0.5861 | $0.0384 | 46.5 |
| Q4 | a cat or a dog | fallback | 0.6897 | 0.6520 | 0.8900 | 0.7526 | $0.0396 | 47.0 |
| Q5 | a car or a truck | fallback | 0.7941 | 0.6850 | 0.9444 | 0.7941 | $0.0396 | 0.489 |
| Q6 | a ship or an airplane | fallback | 0.8732 | 0.7452 | 0.9800 | 0.8467 | $0.0396 | 44.6 |
| Q7 | a vehicle that is not a car | fallback | 0.8807 | 0.5378 | 1.0000 | 0.6994 | $0.0404 | 34.3 |
| Q8 | an animal that is not a dog | accepted | 0.9307 | 0.8385 | 0.9545 | 0.8928 | $0.0040 | 0.121 |
| Q9 | not an airplane | fallback | 0.8077 | 0.9983 | 0.6607 | 0.7952 | $0.0388 | 38.8 |

## COCO

| Predicate | ID | Decision | In-sample F1 | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | a dog | accepted | 1.0000 | 0.3889 | 0.4118 | 0.4000 | $0.0204 | 0.243 |
| Q2 | a car | fallback | 0.8462 | 0.8625 | 0.6273 | 0.7263 | $0.2120 | 48.4 |
| Q3 | a pizza | fallback | 0.8571 | 0.9429 | 0.8919 | 0.9167 | $0.2120 | 1.594 |
| Q4 | a cat or a dog | accepted | 1.0000 | 0.7746 | 0.8088 | 0.7914 | $0.0205 | 0.189 |
| Q5 | a car or a truck | fallback | 0.8462 | 0.9390 | 0.6016 | 0.7333 | $0.2132 | 1.307 |
| Q6 | a dining table or a sports ball | fallback | 0.8108 | 0.6047 | 0.7647 | 0.6753 | $0.2140 | 1.514 |
| Q7 | a vehicle and no motorcycle | fallback | 0.8421 | 0.9557 | 0.6959 | 0.8053 | $0.2132 | 1.281 |
| Q8 | an animal and no person | accepted | 1.0000 | 0.7682 | 0.8923 | 0.8256 | $0.0205 | 0.222 |
| Q9 | no person | fallback | 0.7647 | 0.6586 | 0.3573 | 0.4633 | $0.2120 | 56.3 |

## FSC147

| Predicate | ID | Decision | In-sample F1 | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | geese | fallback | 0.7143 | 0.6164 | 0.9783 | 0.7563 | $0.1616 | 44.1 |
| Q2 | apples | skipped fit | — | 0.8788 | 1.0000 | 0.9355 | $0.1612 | 44.3 |
| Q3 | candles | accepted | 1.0000 | 0.9200 | 0.6571 | 0.7667 | $0.0160 | 0.173 |
| Q4 | geese or pigeons | fallback | 0.8333 | 0.5701 | 0.9242 | 0.7052 | $0.1628 | 35.3 |
| Q5 | apples or tomatoes | fallback | 0.7500 | 0.8116 | 1.0000 | 0.8960 | $0.1620 | 1.112 |
| Q6 | beads or geese | accepted | 0.9231 | 0.4037 | 0.9167 | 0.5605 | $0.0162 | 0.178 |
| Q7 | birds that are not geese | fallback | 0.8000 | 0.8415 | 0.6765 | 0.7500 | $0.1632 | 1.187 |
| Q8 | geese, but no more than 10 of them | fallback | 0.5714 | 0.3654 | 1.0000 | 0.5352 | $0.1652 | 43.9 |
| Q9 | no birds | accepted | 0.9178 | 1.0000 | 0.8216 | 0.9021 | $0.0161 | 0.152 |
