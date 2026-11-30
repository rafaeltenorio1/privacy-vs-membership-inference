| defense (no DP) | setting | test acc. | gap | best AUC | TPR @ 0.1% FPR | emp. ε | DP ε at similar acc. | DP test acc. | DP gap | DP best AUC | DP TPR @ 0.1% FPR | DP emp. ε |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Early stopping | epochs = 2 | 0.650 | 0.070 | 0.575 | 0.28% | 0.63 | 10 | 0.639 | 0.149 | 0.654 | 0.34% | 1.25 |
| Dropout | dropout = 0.7 | 0.616 | 0.069 | 0.587 | 0.33% | 0.94 | 8 | 0.603 | 0.053 | 0.580 | 0.20% | 0.35 |
| Weight decay | weight_decay = 0.01 | 0.595 | 0.061 | 0.576 | 0.30% | 0.81 | 4 | 0.589 | 0.067 | 0.588 | 0.22% | 0.51 |
| Early stopping | epochs = 1 | 0.551 | 0.043 | 0.546 | 0.20% | 0.23 | 4 | 0.589 | 0.067 | 0.588 | 0.22% | 0.51 |
