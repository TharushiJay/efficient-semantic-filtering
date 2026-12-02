# Baseline results

**Predicate** is the query number from `docs/queries/<dataset>.md`. STL-10 rows stay `Q1`.
Another dataset is prefixed (`coco-Q1`) so it does not replace an STL-10 row. **ID** is the
predicate text. **Approach** is the baseline, and for a Lotus cascade also the priority case.
**Query** is the model that ran. Precision, recall, and F1 are scored against that dataset's
labels. Running the same query, dataset, and approach again replaces that row.

`run-results.md` numbers predicates in the order they were run, so its Q2 is not this
file's Q2. Match rows by the ID column.

| Predicate | ID | Approach | Query | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Q1 | an airplane | ThalamusDB | gpt-4.1-mini | 0.8661 | 0.9604 | 0.9108 | $0.0256 | 70.3 |
| Q1 | an airplane | Lotus exact | gpt-4.1-mini | 0.9806 | 1.0000 | 0.9902 | $0.0472 | 108.9 |
| Q1 | an airplane | Embeddings oracle | ViT-B-32-quickgelu | 0.9804 | 0.9901 | 0.9852 | $0.0000 | 0.268 |
| Q1 | an airplane | Proxy | gpt-4.1-mini | 0.5531 | 0.9802 | 0.7071 | $0.0384 | 41.4 |
| Q4 | a cat or a dog | ThalamusDB | gpt-4.1-mini | 0.8924 | 0.7050 | 0.7877 | $0.0268 | 89.5 |
| Q4 | a cat or a dog | Lotus exact | gpt-4.1-mini | 0.9153 | 0.8650 | 0.8895 | $0.0490 | 65.0 |
| Q4 | a cat or a dog | Embeddings oracle | ViT-B-32-quickgelu | 0.8174 | 0.9400 | 0.8744 | $0.0000 | 0.056 |
| Q4 | a cat or a dog | Proxy | gpt-4.1-mini | 0.6520 | 0.8900 | 0.7526 | $0.0396 | 47.0 |
| Q7 | a vehicle that is not a car | ThalamusDB | gpt-4.1-mini | 0.7721 | 0.9632 | 0.8571 | $0.0293 | 96.9 |
| Q7 | a vehicle that is not a car | Lotus exact | gpt-4.1-mini | 0.8038 | 1.0000 | 0.8912 | $0.0492 | 66.0 |
| Q7 | a vehicle that is not a car | Embeddings oracle | ViT-B-32-quickgelu | 0.5069 | 0.8595 | 0.6377 | $0.0000 | 0.047 |
| Q7 | a vehicle that is not a car | Proxy | gpt-4.1-mini | 0.5378 | 1.0000 | 0.6994 | $0.0404 | 34.3 |
| coco-Q1 | a dog | ThalamusDB | gpt-4.1-mini | 1.0000 | 0.9118 | 0.9538 | $0.1992 | 62.6 |
| coco-Q1 | a dog | Lotus exact | gpt-4.1-mini | 0.9118 | 0.9118 | 0.9118 | $0.2208 | 253.4 |
| coco-Q1 | a dog | Embeddings oracle | ViT-B-32-quickgelu | 0.9444 | 0.5000 | 0.6538 | $0.0000 | 0.164 |
| coco-Q1 | a dog | Proxy | gpt-4.1-mini | 0.3889 | 0.4118 | 0.4000 | $0.0204 | 0.243 |
| coco-Q4 | a cat or a dog | ThalamusDB | gpt-4.1-mini | 0.9844 | 0.9265 | 0.9545 | $0.2004 | 80.2 |
| coco-Q4 | a cat or a dog | Lotus exact | gpt-4.1-mini | 0.9429 | 0.9706 | 0.9565 | $0.2223 | 256.2 |
| coco-Q4 | a cat or a dog | Embeddings oracle | ViT-B-32-quickgelu | 0.8906 | 0.8382 | 0.8636 | $0.0000 | 0.033 |
| coco-Q4 | a cat or a dog | Proxy | gpt-4.1-mini | 0.7746 | 0.8088 | 0.7914 | $0.0205 | 0.189 |
| coco-Q7 | a vehicle and no motorcycle | ThalamusDB | gpt-4.1-mini | 0.9565 | 0.1014 | 0.1833 | $0.2084 | 80.6 |
| coco-Q7 | a vehicle and no motorcycle | Lotus exact | gpt-4.1-mini | 0.4803 | 0.9539 | 0.6389 | $0.2220 | 253.1 |
| coco-Q7 | a vehicle and no motorcycle | Embeddings oracle | ViT-B-32-quickgelu | 0.5245 | 0.6406 | 0.5768 | $0.0000 | 0.098 |
| coco-Q7 | a vehicle and no motorcycle | Proxy | gpt-4.1-mini | 0.9557 | 0.6959 | 0.8053 | $0.2132 | 1.281 |
| fsc147-Q1 | geese | ThalamusDB | gpt-4.1-mini | 0.6613 | 0.8913 | 0.7593 | $0.1488 | 59.5 |
| fsc147-Q1 | geese | Lotus exact | gpt-4.1-mini | 0.6875 | 0.9565 | 0.8000 | $0.1704 | 181.3 |
| fsc147-Q1 | geese | Embeddings oracle | ViT-B-32-quickgelu | 0.7250 | 0.6304 | 0.6744 | $0.0000 | 0.120 |
| fsc147-Q1 | geese | Proxy | gpt-4.1-mini | 0.6164 | 0.9783 | 0.7563 | $0.1616 | 44.1 |
| fsc147-Q4 | geese or pigeons | ThalamusDB | gpt-4.1-mini | 0.6630 | 0.9242 | 0.7722 | $0.1502 | 60.0 |
| fsc147-Q4 | geese or pigeons | Lotus exact | gpt-4.1-mini | 0.6889 | 0.9394 | 0.7949 | $0.1729 | 179.1 |
| fsc147-Q4 | geese or pigeons | Embeddings oracle | ViT-B-32-quickgelu | 0.5000 | 0.8182 | 0.6207 | $0.0000 | 0.081 |
| fsc147-Q4 | geese or pigeons | Proxy | gpt-4.1-mini | 0.5701 | 0.9242 | 0.7052 | $0.1628 | 35.3 |
| fsc147-Q7 | birds that are not geese | ThalamusDB | gpt-4.1-mini | 0.8750 | 0.0686 | 0.1273 | $0.1539 | 63.8 |
| fsc147-Q7 | birds that are not geese | Lotus exact | gpt-4.1-mini | 0.6111 | 0.8627 | 0.7154 | $0.1720 | 170.9 |
| fsc147-Q7 | birds that are not geese | Embeddings oracle | ViT-B-32-quickgelu | 0.6736 | 0.9510 | 0.7886 | $0.0000 | 0.064 |
| fsc147-Q7 | birds that are not geese | Proxy | gpt-4.1-mini | 0.8415 | 0.6765 | 0.7500 | $0.1632 | 1.187 |
| Q2 | a monkey | ThalamusDB | gpt-4.1-mini | 0.9577 | 0.6667 | 0.7861 | $0.0256 | 52.4 |
| Q2 | a monkey | Lotus exact | gpt-4.1-mini | 0.7778 | 0.6176 | 0.6885 | $0.0472 | 59.7 |
| Q2 | a monkey | Embeddings oracle | ViT-B-32-quickgelu | 0.9703 | 0.9608 | 0.9655 | $0.0000 | 0.050 |
| Q2 | a monkey | Proxy | gpt-4.1-mini | 0.7727 | 0.8333 | 0.8019 | $0.0384 | 39.3 |
| Q3 | a horse | ThalamusDB | gpt-4.1-mini | 0.7000 | 0.8922 | 0.7845 | $0.0256 | 54.9 |
| Q3 | a horse | Lotus exact | gpt-4.1-mini | 0.9485 | 0.9020 | 0.9246 | $0.0472 | 62.1 |
| Q3 | a horse | Embeddings oracle | ViT-B-32-quickgelu | 0.9368 | 0.8725 | 0.9036 | $0.0000 | 0.045 |
| Q3 | a horse | Proxy | gpt-4.1-mini | 0.4236 | 0.9510 | 0.5861 | $0.0384 | 46.5 |
| Q5 | a car or a truck | ThalamusDB | gpt-4.1-mini | 0.7689 | 0.9747 | 0.8597 | $0.0268 | 65.4 |
| Q5 | a car or a truck | Lotus exact | gpt-4.1-mini | 0.9552 | 0.9697 | 0.9624 | $0.0485 | 59.5 |
| Q5 | a car or a truck | Embeddings oracle | ViT-B-32-quickgelu | 0.8878 | 0.9192 | 0.9032 | $0.0000 | 0.044 |
| Q5 | a car or a truck | Proxy | gpt-4.1-mini | 0.6850 | 0.9444 | 0.7941 | $0.0396 | 0.489 |
| Q6 | a ship or an airplane | ThalamusDB | gpt-4.1-mini | 0.9606 | 0.9750 | 0.9677 | $0.0268 | 135.6 |
| Q6 | a ship or an airplane | Lotus exact | gpt-4.1-mini | 0.9804 | 1.0000 | 0.9901 | $0.0500 | 64.4 |
| Q6 | a ship or an airplane | Embeddings oracle | ViT-B-32-quickgelu | 0.9563 | 0.9850 | 0.9704 | $0.0000 | 0.038 |
| Q6 | a ship or an airplane | Proxy | gpt-4.1-mini | 0.7452 | 0.9800 | 0.8467 | $0.0396 | 44.6 |
| Q8 | an animal that is not a dog | ThalamusDB | gpt-4.1-mini | 0.9635 | 0.7826 | 0.8637 | $0.0286 | 50.7 |
| Q8 | an animal that is not a dog | Lotus exact | gpt-4.1-mini | 0.9576 | 0.9822 | 0.9698 | $0.0492 | 65.6 |
| Q8 | an animal that is not a dog | Embeddings oracle | ViT-B-32-quickgelu | 0.8322 | 0.9802 | 0.9002 | $0.0000 | 0.036 |
| Q8 | an animal that is not a dog | Proxy | gpt-4.1-mini | 0.8385 | 0.9545 | 0.8928 | $0.0040 | 0.121 |
| Q9 | not an airplane | ThalamusDB | gpt-4.1-mini | 1.0000 | 0.5373 | 0.6990 | $0.0349 | 60.2 |
| Q9 | not an airplane | Lotus exact | gpt-4.1-mini | 1.0000 | 1.0000 | 1.0000 | $0.0476 | 65.8 |
| Q9 | not an airplane | Embeddings oracle | ViT-B-32-quickgelu | 0.8990 | 1.0000 | 0.9468 | $0.0000 | 0.037 |
| Q9 | not an airplane | Proxy | gpt-4.1-mini | 0.9983 | 0.6607 | 0.7952 | $0.0388 | 38.8 |
| coco-Q2 | a car | ThalamusDB | gpt-4.1-mini | 0.8906 | 0.5182 | 0.6552 | $0.1992 | 58.7 |
| coco-Q2 | a car | Lotus exact | gpt-4.1-mini | 0.8544 | 0.8000 | 0.8263 | $0.2208 | 239.7 |
| coco-Q2 | a car | Embeddings oracle | ViT-B-32-quickgelu | 0.3588 | 0.4273 | 0.3900 | $0.0000 | 0.106 |
| coco-Q2 | a car | Proxy | gpt-4.1-mini | 0.8625 | 0.6273 | 0.7263 | $0.2120 | 48.4 |
| coco-Q3 | a pizza | ThalamusDB | gpt-4.1-mini | 1.0000 | 0.7838 | 0.8788 | $0.1992 | 66.1 |
| coco-Q3 | a pizza | Lotus exact | gpt-4.1-mini | 0.9706 | 0.8919 | 0.9296 | $0.2208 | 238.0 |
| coco-Q3 | a pizza | Embeddings oracle | ViT-B-32-quickgelu | 0.8929 | 0.6757 | 0.7692 | $0.0000 | 0.127 |
| coco-Q3 | a pizza | Proxy | gpt-4.1-mini | 0.9429 | 0.8919 | 0.9167 | $0.2120 | 1.594 |
| coco-Q5 | a car or a truck | ThalamusDB | gpt-4.1-mini | 0.9412 | 0.6250 | 0.7512 | $0.2004 | 59.7 |
| coco-Q5 | a car or a truck | Lotus exact | gpt-4.1-mini | 0.8824 | 0.8203 | 0.8502 | $0.2220 | 238.5 |
| coco-Q5 | a car or a truck | Embeddings oracle | ViT-B-32-quickgelu | 0.4277 | 0.5781 | 0.4917 | $0.0000 | 0.036 |
| coco-Q5 | a car or a truck | Proxy | gpt-4.1-mini | 0.9390 | 0.6016 | 0.7333 | $0.2132 | 1.307 |
| coco-Q6 | a dining table or a sports ball | ThalamusDB | gpt-4.1-mini | 0.7263 | 0.5074 | 0.5974 | $0.2033 | 67.7 |
| coco-Q6 | a dining table or a sports ball | Lotus exact | gpt-4.1-mini | 0.7537 | 0.7426 | 0.7481 | $0.2268 | 242.7 |
| coco-Q6 | a dining table or a sports ball | Embeddings oracle | ViT-B-32-quickgelu | 0.3451 | 0.5735 | 0.4309 | $0.0000 | 0.041 |
| coco-Q6 | a dining table or a sports ball | Proxy | gpt-4.1-mini | 0.6047 | 0.7647 | 0.6753 | $0.2140 | 1.514 |
| coco-Q8 | an animal and no person | ThalamusDB | gpt-4.1-mini | 0.9675 | 0.9154 | 0.9407 | $0.2012 | 81.3 |
| coco-Q8 | an animal and no person | Lotus exact | gpt-4.1-mini | 0.2754 | 1.0000 | 0.4319 | $0.2220 | 240.6 |
| coco-Q8 | an animal and no person | Embeddings oracle | ViT-B-32-quickgelu | 0.5595 | 0.7231 | 0.6309 | $0.0000 | 0.044 |
| coco-Q8 | an animal and no person | Proxy | gpt-4.1-mini | 0.7682 | 0.8923 | 0.8256 | $0.0205 | 0.222 |
| coco-Q9 | no person | ThalamusDB | gpt-4.1-mini | 0.9586 | 0.9586 | 0.9586 | $0.1994 | 71.9 |
| coco-Q9 | no person | Lotus exact | gpt-4.1-mini | 0.9398 | 0.9869 | 0.9628 | $0.2208 | 237.6 |
| coco-Q9 | no person | Embeddings oracle | ViT-B-32-quickgelu | 0.4644 | 0.9956 | 0.6334 | $0.0000 | 0.042 |
| coco-Q9 | no person | Proxy | gpt-4.1-mini | 0.6586 | 0.3573 | 0.4633 | $0.2120 | 56.3 |
| fsc147-Q2 | apples | ThalamusDB | gpt-4.1-mini | 0.9667 | 1.0000 | 0.9831 | $0.1484 | 71.1 |
| fsc147-Q2 | apples | Lotus exact | gpt-4.1-mini | 0.8788 | 1.0000 | 0.9355 | $0.1700 | 278.4 |
| fsc147-Q2 | apples | Embeddings oracle | ViT-B-32-quickgelu | 0.9600 | 0.8276 | 0.8889 | $0.0000 | 0.067 |
| fsc147-Q2 | apples | Proxy | gpt-4.1-mini | 0.8788 | 1.0000 | 0.9355 | $0.1612 | 44.3 |
| fsc147-Q3 | candles | ThalamusDB | gpt-4.1-mini | 0.9189 | 0.9714 | 0.9444 | $0.1484 | 62.6 |
| fsc147-Q3 | candles | Lotus exact | gpt-4.1-mini | 0.8750 | 1.0000 | 0.9333 | $0.1700 | 449.5 |
| fsc147-Q3 | candles | Embeddings oracle | ViT-B-32-quickgelu | 0.6512 | 0.8000 | 0.7179 | $0.0000 | 0.147 |
| fsc147-Q3 | candles | Proxy | gpt-4.1-mini | 0.9200 | 0.6571 | 0.7667 | $0.0160 | 0.173 |
| fsc147-Q5 | apples or tomatoes | ThalamusDB | gpt-4.1-mini | 0.9310 | 0.9643 | 0.9474 | $0.1493 | 57.2 |
| fsc147-Q5 | apples or tomatoes | Lotus exact | gpt-4.1-mini | 0.8000 | 1.0000 | 0.8889 | $0.1716 | 368.3 |
| fsc147-Q5 | apples or tomatoes | Embeddings oracle | ViT-B-32-quickgelu | 0.8519 | 0.8214 | 0.8364 | $0.0000 | 0.054 |
| fsc147-Q5 | apples or tomatoes | Proxy | gpt-4.1-mini | 0.8116 | 1.0000 | 0.8960 | $0.1620 | 1.112 |
| fsc147-Q6 | beads or geese | ThalamusDB | gpt-4.1-mini | 0.5685 | 0.8646 | 0.6860 | $0.1531 | 57.7 |
| fsc147-Q6 | beads or geese | Lotus exact | gpt-4.1-mini | 0.5026 | 1.0000 | 0.6690 | $0.1759 | 228.3 |
| fsc147-Q6 | beads or geese | Embeddings oracle | ViT-B-32-quickgelu | 0.5772 | 0.7396 | 0.6484 | $0.0000 | 0.098 |
| fsc147-Q6 | beads or geese | Proxy | gpt-4.1-mini | 0.4037 | 0.9167 | 0.5605 | $0.0162 | 0.178 |
| fsc147-Q8 | geese, but no more than 10 of them | ThalamusDB | gpt-4.1-mini | 0.6000 | 0.1579 | 0.2500 | $0.1592 | 61.0 |
| fsc147-Q8 | geese, but no more than 10 of them | Lotus exact | gpt-4.1-mini | 0.4390 | 0.9474 | 0.6000 | $0.1740 | 170.4 |
| fsc147-Q8 | geese, but no more than 10 of them | Embeddings oracle | ViT-B-32-quickgelu | 0.3902 | 0.8421 | 0.5333 | $0.0000 | 0.108 |
| fsc147-Q8 | geese, but no more than 10 of them | Proxy | gpt-4.1-mini | 0.3654 | 1.0000 | 0.5352 | $0.1652 | 43.9 |
| fsc147-Q9 | no birds | ThalamusDB | gpt-4.1-mini | 1.0000 | 0.8016 | 0.8899 | $0.1553 | 64.1 |
| fsc147-Q9 | no birds | Lotus exact | gpt-4.1-mini | 1.0000 | 0.9401 | 0.9691 | $0.1704 | 169.7 |
| fsc147-Q9 | no birds | Embeddings oracle | ViT-B-32-quickgelu | 0.8520 | 1.0000 | 0.9201 | $0.0000 | 0.061 |
| fsc147-Q9 | no birds | Proxy | gpt-4.1-mini | 1.0000 | 0.8216 | 0.9021 | $0.0161 | 0.152 |
