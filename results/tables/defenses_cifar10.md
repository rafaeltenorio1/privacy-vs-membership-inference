| defense (no DP) | setting | test acc. | gap | best AUC | TPR @ 0.1% FPR | emp. ε | DP ε at similar acc. | DP test acc. | DP gap | DP best AUC | DP TPR @ 0.1% FPR | DP emp. ε |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Weight decay | weight_decay = 0.3 | 0.635 | 0.076 | 0.631 | 0.62% | 1.43 | 10 | 0.636 | 0.067 | 0.631 | 0.44% | 1.04 |
| Early stopping | epochs = 3 | 0.633 | 0.072 | 0.620 | 0.50% | 1.07 | 8 | 0.633 | 0.066 | 0.621 | 0.38% | 0.93 |
| Weight decay | weight_decay = 1 | 0.610 | 0.041 | 0.578 | 0.23% | 0.42 | 4 | 0.620 | 0.045 | 0.592 | 0.25% | 0.74 |
| Early stopping | epochs = 1 | 0.602 | 0.037 | 0.566 | 0.21% | 0.44 | 2 | 0.597 | 0.030 | 0.563 | 0.18% | 0.44 |
