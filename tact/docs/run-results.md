# Run results

**Predicate** is the query id for that phrase. **ID** is the predicate text. A profiling row
records that stage's dollar cost and wall-clock seconds, and leaves precision, recall, and F1
blank. An execution row records the weight setting, the schedule that ran, and that run's
precision, recall, F1, dollar cost, and wall-clock seconds. Running the same predicate text
again replaces the matching row. Re-profiling a predicate also removes its execution rows,
since those came from the earlier profiling run. A new phrase is added. STL-10 stores the
phrase alone. Another dataset prefixes it (`coco: a dog`) so the same words do not replace
an STL-10 row.

The Q1 rows are the airplane run already written up in `results-analysis.md`. That profiling
time is summed call latency, because wall-clock time was not stored for it. Rows added after
those use wall-clock seconds.

| Predicate | ID | Approach | Query | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Q1 | an airplane | Profiling |  |  |  |  | $0.0736 | 70.7 |
| Q1 | an airplane | precision = 1, others 0 | gpt-4.1-mini@5x5 (x2 AND) | 0.9583 | 0.9109 | 0.9340 | $0.0158 | 5.060 |
| Q1 | an airplane | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@5x5 | 0.1205 | 1.0000 | 0.2151 | $0.0006 | 1.600 |
| Q1 | an airplane | cost = 1, others 0 | embedding@p10 | 0.7710 | 1.0000 | 0.8707 | $0.0000 | 0.029 |
| Q1 | an airplane | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@5x5 (x2 OR) | 0.9490 | 0.9208 | 0.9347 | $0.0158 | 5.385 |
| Q2 | a cat or a dog | Profiling |  |  |  |  | $0.0775 | 76.2 |
| Q2 | a cat or a dog | precision = 1, others 0 | embedding@p20 AND gpt-4.1-mini@4x4 | 0.8415 | 0.6935 | 0.7603 | $0.0028 | 1.834 |
| Q2 | a cat or a dog | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@4x4 | 0.2314 | 1.0000 | 0.3758 | $0.0008 | 1.108 |
| Q2 | a cat or a dog | cost = 1, others 0 | embedding@p20 | 0.7461 | 0.9598 | 0.8396 | $0.0000 | 0.034 |
| Q2 | a cat or a dog | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p50 OR gpt-4.1-mini@4x4 | 0.3473 | 1.0000 | 0.5155 | $0.0039 | 1.896 |
| Q3 | a vehicle that is not a car | Profiling |  |  |  |  | $0.0774 | 72.9 |
| Q3 | a vehicle that is not a car | precision = 1, others 0 | gpt-4.1-mini@2x2 (x2 AND) | 0.8179 | 0.8863 | 0.8507 | $0.0381 | 24.8 |
| Q3 | a vehicle that is not a car | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.3497 | 1.0000 | 0.5182 | $0.0039 | 7.259 |
| Q3 | a vehicle that is not a car | cost = 1, others 0 | embedding@p50 | 0.5028 | 0.9130 | 0.6485 | $0.0000 | 0.049 |
| Q3 | a vehicle that is not a car | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@2x2 OR gpt-4.1-mini@5x5 | 0.7755 | 0.9933 | 0.8710 | $0.0215 | 9.471 |
| Q4 | coco: a dog | Profiling |  |  |  |  | $0.0970 | 29.9 |
| Q4 | coco: a dog | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 0.9091 | 0.8824 | 0.8955 | $0.7871 | 98.0 |
| Q4 | coco: a dog | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@2x2 | 0.0404 | 1.0000 | 0.0776 | $0.0014 | 1.718 |
| Q4 | coco: a dog | cost = 1, others 0 | embedding@p20 | 0.1551 | 0.8529 | 0.2624 | $0.0000 | 0.046 |
| Q4 | coco: a dog | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p80 OR gpt-4.1-mini@2x2 | 0.0436 | 1.0000 | 0.0836 | $0.0029 | 2.204 |
| Q5 | coco: a cat or a dog | Profiling |  |  |  |  | $0.0992 | 35.9 |
| Q5 | coco: a cat or a dog | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 0.9524 | 0.8824 | 0.9160 | $0.7879 | 97.9 |
| Q5 | coco: a cat or a dog | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@2x2 | 0.0810 | 1.0000 | 0.1498 | $0.0016 | 1.928 |
| Q5 | coco: a cat or a dog | cost = 1, others 0 | embedding@p20 | 0.3265 | 0.9412 | 0.4848 | $0.0000 | 0.049 |
| Q5 | coco: a cat or a dog | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p80 OR gpt-4.1-mini@2x2 | 0.0862 | 1.0000 | 0.1587 | $0.0028 | 2.399 |
| Q6 | coco: a vehicle and no motorcycle | Profiling |  |  |  |  | $0.1033 | 40.6 |
| Q6 | coco: a vehicle and no motorcycle | precision = 1, others 0 | gpt-4.1-mini@1x1 (x2 AND) | 0.9545 | 0.6901 | 0.8011 | $0.3853 | 89.6 |
| Q6 | coco: a vehicle and no motorcycle | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.2497 | 0.9906 | 0.3989 | $0.0175 | 4.726 |
| Q6 | coco: a vehicle and no motorcycle | cost = 1, others 0 | embedding@p30 | 0.5157 | 0.6948 | 0.5920 | $0.0000 | 0.053 |
| Q6 | coco: a vehicle and no motorcycle | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.2497 | 0.9906 | 0.3989 | $0.0175 | 4.726 |
| Q7 | fsc147: geese | Profiling |  |  |  |  | $0.0936 | 78.5 |
| Q7 | fsc147: geese | precision = 1, others 0 | embedding@p10 AND gpt-4o-mini@2x2 | 0.4412 | 0.6522 | 0.5263 | $0.0147 | 3.963 |
| Q7 | fsc147: geese | recall = 1, others 0 | embedding@p90 OR gpt-4o-mini@2x2 | 0.0571 | 1.0000 | 0.1081 | $0.0115 | 2.266 |
| Q7 | fsc147: geese | cost = 1, others 0 | embedding@p10 | 0.3237 | 0.9783 | 0.4865 | $0.0000 | 0.046 |
| Q7 | fsc147: geese | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p10 AND gpt-4o-mini@2x2 | 0.4412 | 0.6522 | 0.5263 | $0.0147 | 3.963 |
| Q8 | fsc147: geese or pigeons | Profiling |  |  |  |  | $0.0956 | 31.1 |
| Q8 | fsc147: geese or pigeons | precision = 1, others 0 | embedding@p20 AND gpt-4.1-mini@1x1 | 0.5849 | 0.9394 | 0.7209 | $0.0316 | 8.541 |
| Q8 | fsc147: geese or pigeons | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@2x2 | 0.0801 | 1.0000 | 0.1483 | $0.0019 | 1.802 |
| Q8 | fsc147: geese or pigeons | cost = 1, others 0 | embedding@p20 | 0.3316 | 0.9848 | 0.4962 | $0.0000 | 0.041 |
| Q8 | fsc147: geese or pigeons | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p20 OR gpt-4.1-mini@2x2 | 0.2902 | 0.9848 | 0.4483 | $0.0146 | 7.296 |
| Q9 | fsc147: birds that are not geese | Profiling |  |  |  |  | $0.0974 | 33.8 |
| Q9 | fsc147: birds that are not geese | precision = 1, others 0 | gpt-4.1-mini@1x1 (x2 AND) | 0.8701 | 0.6569 | 0.7486 | $0.2940 | 78.2 |
| Q9 | fsc147: birds that are not geese | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.1235 | 1.0000 | 0.2198 | $0.0138 | 4.087 |
| Q9 | fsc147: birds that are not geese | cost = 1, others 0 | embedding@p20 | 0.5050 | 1.0000 | 0.6711 | $0.0000 | 0.041 |
| Q9 | fsc147: birds that are not geese | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p20 OR gpt-4.1-mini@1x1 | 0.4834 | 1.0000 | 0.6518 | $0.1141 | 27.9 |
| Q10 | a monkey | Profiling |  |  |  |  | $0.0806 | 36.1 |
| Q10 | a monkey | precision = 1, others 0 | gpt-4o-mini@2x2 (x2 AND) | 0.8716 | 0.9314 | 0.9005 | $0.1995 | 21.4 |
| Q10 | a monkey | recall = 1, others 0 | embedding@p95 OR gpt-4.1-mini@2x2 | 0.1203 | 1.0000 | 0.2147 | $0.0014 | 1.775 |
| Q10 | a monkey | cost = 1, others 0 | embedding@p20 | 0.4268 | 1.0000 | 0.5982 | $0.0000 | 0.065 |
| Q10 | a monkey | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p95 OR gpt-4.1-mini@2x2 | 0.1203 | 1.0000 | 0.2147 | $0.0014 | 1.775 |
| Q11 | a horse | Profiling |  |  |  |  | $0.0791 | 27.3 |
| Q11 | a horse | precision = 1, others 0 | embedding@p30 AND gpt-4.1-mini@2x2 | 0.6503 | 0.9118 | 0.7592 | $0.0064 | 3.517 |
| Q11 | a horse | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@2x2 | 0.1226 | 1.0000 | 0.2184 | $0.0018 | 1.773 |
| Q11 | a horse | cost = 1, others 0 | embedding@p30 | 0.3148 | 1.0000 | 0.4789 | $0.0000 | 0.065 |
| Q11 | a horse | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p40 | 0.2470 | 1.0000 | 0.3961 | $0.0000 | 0.033 |
| Q12 | a car or a truck | Profiling |  |  |  |  | $0.0806 | 29.7 |
| Q12 | a car or a truck | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 0.9844 | 0.9594 | 0.9717 | $0.7879 | 98.2 |
| Q12 | a car or a truck | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.2417 | 1.0000 | 0.3893 | $0.0046 | 4.410 |
| Q12 | a car or a truck | cost = 1, others 0 | embedding@p20 | 0.8927 | 0.9289 | 0.9104 | $0.0000 | 0.030 |
| Q12 | a car or a truck | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@1x1 (x2 OR) | 0.6424 | 0.9848 | 0.7776 | $0.0713 | 64.8 |
| Q13 | a ship or an airplane | Profiling |  |  |  |  | $0.0798 | 31.0 |
| Q13 | a ship or an airplane | precision = 1, others 0 | gpt-4.1-mini@4x4 (x2 AND) | 0.9577 | 0.9050 | 0.9306 | $0.0190 | 6.499 |
| Q13 | a ship or an airplane | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@4x4 | 0.2358 | 1.0000 | 0.3817 | $0.0008 | 0.978 |
| Q13 | a ship or an airplane | cost = 1, others 0 | embedding@p20 | 1.0000 | 0.8500 | 0.9189 | $0.0000 | 0.032 |
| Q13 | a ship or an airplane | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@4x4 (x2 AND) | 0.9577 | 0.9050 | 0.9306 | $0.0190 | 6.499 |
| Q14 | an animal that is not a dog | Profiling |  |  |  |  | $0.0835 | 31.2 |
| Q14 | an animal that is not a dog | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 0.9825 | 0.9980 | 0.9902 | $0.7884 | 98.6 |
| Q14 | an animal that is not a dog | recall = 1, others 0 | embedding@p95 OR gpt-4.1-mini@1x1 | 0.5495 | 1.0000 | 0.7093 | $0.0013 | 1.939 |
| Q14 | an animal that is not a dog | cost = 1, others 0 | embedding@p50 | 0.8360 | 0.9188 | 0.8755 | $0.0000 | 0.032 |
| Q14 | an animal that is not a dog | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@4x4 (x2 OR) | 0.9482 | 0.9069 | 0.9271 | $0.0207 | 6.588 |
| Q15 | not an airplane | Profiling |  |  |  |  | $0.0827 | 30.1 |
| Q15 | not an airplane | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 1.0000 | 0.9989 | 0.9994 | $0.7873 | 123.8 |
| Q15 | not an airplane | recall = 1, others 0 | gpt-4o-mini@1x1 (x2 OR) | 1.0000 | 1.0000 | 1.0000 | $0.7873 | 147.3 |
| Q15 | not an airplane | cost = 1, others 0 | embedding@p95 | 0.9029 | 0.9511 | 0.9263 | $0.0000 | 0.033 |
| Q15 | not an airplane | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@4x4 OR gpt-4.1-mini@5x5 | 0.9771 | 0.9967 | 0.9868 | $0.0117 | 4.450 |
| Q16 | coco: a car | Profiling |  |  |  |  | $0.0976 | 30.3 |
| Q16 | coco: a car | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 0.7722 | 0.5596 | 0.6489 | $0.7871 | 98.8 |
| Q16 | coco: a car | recall = 1, others 0 | embedding@p90 OR gpt-4o-mini@1x1 | 0.1341 | 0.9817 | 0.2359 | $0.0512 | 6.608 |
| Q16 | coco: a car | cost = 1, others 0 | embedding@p20 | 0.3048 | 0.5872 | 0.4013 | $0.0000 | 0.033 |
| Q16 | coco: a car | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p90 OR gpt-4o-mini@1x1 | 0.1341 | 0.9817 | 0.2359 | $0.0512 | 6.608 |
| Q17 | coco: a pizza | Profiling |  |  |  |  | $0.0974 | 27.0 |
| Q17 | coco: a pizza | precision = 1, others 0 | gpt-4.1-mini@1x1 (x2 AND) | 0.9429 | 0.9167 | 0.9296 | $0.3831 | 77.2 |
| Q17 | coco: a pizza | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@3x3 | 0.0441 | 1.0000 | 0.0845 | $0.0011 | 1.375 |
| Q17 | coco: a pizza | cost = 1, others 0 | embedding@p10 | 0.2913 | 0.8333 | 0.4317 | $0.0000 | 0.029 |
| Q17 | coco: a pizza | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p80 OR gpt-4.1-mini@3x3 | 0.0486 | 0.9722 | 0.0926 | $0.0024 | 1.889 |
| Q18 | coco: a car or a truck | Profiling |  |  |  |  | $0.0988 | 31.6 |
| Q18 | coco: a car or a truck | precision = 1, others 0 | gpt-4o-mini@1x1 AND gpt-4.1-mini@1x1 | 0.9630 | 0.4127 | 0.5778 | $0.2237 | 43.0 |
| Q18 | coco: a car or a truck | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.1574 | 0.9841 | 0.2713 | $0.0271 | 7.932 |
| Q18 | coco: a car or a truck | cost = 1, others 0 | embedding@p20 | 0.3960 | 0.6349 | 0.4878 | $0.0000 | 0.028 |
| Q18 | coco: a car or a truck | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4o-mini@1x1 AND gpt-4.1-mini@1x1 | 0.9630 | 0.4127 | 0.5778 | $0.2237 | 43.0 |
| Q19 | coco: a dining table or a sports ball | Profiling |  |  |  |  | $0.1021 | 32.5 |
| Q19 | coco: a dining table or a sports ball | precision = 1, others 0 | gpt-4.1-mini@1x1 (x2 AND) | 0.6235 | 0.7710 | 0.6894 | $0.3867 | 79.3 |
| Q19 | coco: a dining table or a sports ball | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.1534 | 1.0000 | 0.2660 | $0.0143 | 4.073 |
| Q19 | coco: a dining table or a sports ball | cost = 1, others 0 | embedding@p70 | 0.2016 | 0.9542 | 0.3329 | $0.0000 | 0.036 |
| Q19 | coco: a dining table or a sports ball | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p80 OR gpt-4.1-mini@1x1 | 0.1769 | 0.9924 | 0.3002 | $0.0400 | 9.661 |
| Q20 | coco: an animal and no person | Profiling |  |  |  |  | $0.1005 | 29.3 |
| Q20 | coco: an animal and no person | precision = 1, others 0 | gpt-4.1-mini@1x1 (x2 AND) | 0.9328 | 0.9615 | 0.9470 | $0.3853 | 81.0 |
| Q20 | coco: an animal and no person | recall = 1, others 0 | embedding@p90 OR gpt-4o-mini@1x1 | 0.1544 | 1.0000 | 0.2675 | $0.0320 | 4.384 |
| Q20 | coco: an animal and no person | cost = 1, others 0 | embedding@p20 | 0.5417 | 0.8000 | 0.6460 | $0.0000 | 0.028 |
| Q20 | coco: an animal and no person | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4o-mini@1x1 AND gpt-4.1-mini@1x1 | 0.9403 | 0.9692 | 0.9545 | $0.2465 | 47.1 |
| Q21 | coco: no person | Profiling |  |  |  |  | $0.1049 | 35.5 |
| Q21 | coco: no person | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 0.8135 | 0.9256 | 0.8659 | $0.7871 | 97.1 |
| Q21 | coco: no person | recall = 1, others 0 | gpt-4.1-mini@4x4 (x2 OR) | 0.6667 | 0.9584 | 0.7864 | $0.0216 | 8.985 |
| Q21 | coco: no person | cost = 1, others 0 | embedding@p95 | 0.4901 | 0.9737 | 0.6520 | $0.0000 | 0.039 |
| Q21 | coco: no person | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@3x3 (x2 OR) | 0.6514 | 0.9365 | 0.7684 | $0.0260 | 11.6 |
| Q22 | fsc147: apples | Profiling |  |  |  |  | $0.0929 | 30.5 |
| Q22 | fsc147: apples | precision = 1, others 0 | embedding@p1 | 0.7273 | 0.8276 | 0.7742 | $0.0000 | 0.090 |
| Q22 | fsc147: apples | recall = 1, others 0 | embedding@p1 | 0.7273 | 0.8276 | 0.7742 | $0.0000 | 0.090 |
| Q22 | fsc147: apples | cost = 1, others 0 | embedding@p1 | 0.7273 | 0.8276 | 0.7742 | $0.0000 | 0.090 |
| Q22 | fsc147: apples | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p1 | 0.7273 | 0.8276 | 0.7742 | $0.0000 | 0.090 |
| Q23 | fsc147: candles | Profiling |  |  |  |  | $0.0932 | 33.5 |
| Q23 | fsc147: candles | precision = 1, others 0 | gpt-4.1-mini@1x1 AND gpt-4o-mini@2x2 | 0.9032 | 0.8000 | 0.8485 | $0.1079 | 12.6 |
| Q23 | fsc147: candles | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@5x5 | 0.0431 | 1.0000 | 0.0825 | $0.0009 | 1.043 |
| Q23 | fsc147: candles | cost = 1, others 0 | embedding@p20 | 0.2465 | 1.0000 | 0.3955 | $0.0000 | 0.029 |
| Q23 | fsc147: candles | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p20 OR gpt-4.1-mini@5x5 | 0.2318 | 1.0000 | 0.3763 | $0.0066 | 2.847 |
| Q24 | fsc147: apples or tomatoes | Profiling |  |  |  |  | $0.0945 | 29.7 |
| Q24 | fsc147: apples or tomatoes | precision = 1, others 0 | gpt-4.1-mini@1x1 (x2 AND) | 0.8750 | 1.0000 | 0.9333 | $0.2918 | 75.6 |
| Q24 | fsc147: apples or tomatoes | recall = 1, others 0 | embedding@p90 OR gpt-4o-mini@3x3 | 0.0706 | 1.0000 | 0.1319 | $0.0058 | 1.448 |
| Q24 | fsc147: apples or tomatoes | cost = 1, others 0 | embedding@p20 | 0.2500 | 0.9821 | 0.3986 | $0.0000 | 0.033 |
| Q24 | fsc147: apples or tomatoes | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@1x1 (x2 OR) | 0.7887 | 1.0000 | 0.8819 | $0.2918 | 75.5 |
| Q25 | fsc147: beads or geese | Profiling |  |  |  |  | $0.0969 | 34.7 |
| Q25 | fsc147: beads or geese | precision = 1, others 0 | gpt-4.1-mini@1x1 (x2 AND) | 0.3780 | 1.0000 | 0.5486 | $0.2925 | 76.2 |
| Q25 | fsc147: beads or geese | recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@1x1 | 0.1161 | 1.0000 | 0.2080 | $0.0154 | 5.149 |
| Q25 | fsc147: beads or geese | cost = 1, others 0 | embedding@p20 | 0.3622 | 0.9583 | 0.5257 | $0.0000 | 0.030 |
| Q25 | fsc147: beads or geese | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@1x1 (x2 OR) | 0.3200 | 1.0000 | 0.4848 | $0.2925 | 75.5 |
| Q26 | fsc147: geese, but no more than 10 of them | Profiling |  |  |  |  | $0.0961 | 29.8 |
| Q26 | fsc147: geese, but no more than 10 of them | precision = 1, others 0 | embedding@p10 OR gpt-4o-mini@2x2 | 0.1258 | 1.0000 | 0.2235 | $0.0849 | 10.6 |
| Q26 | fsc147: geese, but no more than 10 of them | recall = 1, others 0 | embedding@p90 OR gpt-4o-mini@2x2 | 0.0236 | 1.0000 | 0.0461 | $0.0107 | 1.909 |
| Q26 | fsc147: geese, but no more than 10 of them | cost = 1, others 0 | embedding@p10 | 0.1367 | 1.0000 | 0.2405 | $0.0000 | 0.032 |
| Q26 | fsc147: geese, but no more than 10 of them | precision = 0.5, recall = 0.5, cost = 0.2 | embedding@p10 OR gpt-4o-mini@2x2 | 0.1258 | 1.0000 | 0.2235 | $0.0849 | 10.6 |
| Q27 | fsc147: no birds | Profiling |  |  |  |  | $0.1014 | 35.9 |
| Q27 | fsc147: no birds | precision = 1, others 0 | gpt-4o-mini@1x1 (x2 AND) | 0.9988 | 0.9965 | 0.9976 | $0.7871 | 97.6 |
| Q27 | fsc147: no birds | recall = 1, others 0 | gpt-4o-mini@1x1 (x2 OR) | 0.9872 | 0.9988 | 0.9930 | $0.7871 | 153.0 |
| Q27 | fsc147: no birds | cost = 1, others 0 | embedding@p95 | 0.8597 | 0.9741 | 0.9133 | $0.0000 | 0.032 |
| Q27 | fsc147: no birds | precision = 0.5, recall = 0.5, cost = 0.2 | gpt-4.1-mini@4x4 (x2 OR) | 0.9853 | 0.9482 | 0.9664 | $0.0225 | 7.716 |
