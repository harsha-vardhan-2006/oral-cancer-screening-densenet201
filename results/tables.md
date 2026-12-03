
## Proposed configuration, mean ± std over seeds

| dataset        |   seeds |   tuned_thr | tuned_accuracy   | 0.5_accuracy   | tuned_balanced_accuracy   | 0.5_balanced_accuracy   | tuned_sensitivity   | 0.5_sensitivity   | tuned_specificity   | 0.5_specificity   | tuned_precision   | 0.5_precision   | tuned_f1     | 0.5_f1       | auc             |
|:---------------|--------:|------------:|:-----------------|:---------------|:--------------------------|:------------------------|:--------------------|:------------------|:--------------------|:------------------|:------------------|:----------------|:-------------|:-------------|:----------------|
| Histopathology |       3 |       0.603 | 87.83 ± 3.21     | 89.68 ± 0.79   | 86.13 ± 1.39              | 85.91 ± 1.73            | 89.47 ± 5.57        | 93.33 ± 0.61      | 82.80 ± 4.93        | 78.49 ± 3.72      | 94.15 ± 1.29      | 93.02 ± 1.10    | 91.67 ± 2.52 | 93.17 ± 0.49 | 0.9383 ± 0.0159 |
| SMART-OM       |       3 |       0.563 | 89.08 ± 2.67     | 88.01 ± 2.32   | 79.87 ± 2.91              | 81.42 ± 2.22            | 67.90 ± 7.71        | 72.84 ± 2.14      | 91.85 ± 3.63        | 89.99 ± 2.35      | 53.74 ± 9.58      | 49.22 ± 6.40    | 59.28 ± 4.77 | 58.64 ± 5.27 | 0.8931 ± 0.0104 |

## Operating point targeting 90% sensitivity (screening use)

| dataset        |   val_thr_for_90sens | test_sens    | test_spec    | test_f1      |
|:---------------|---------------------:|:-------------|:-------------|:-------------|
| Histopathology |                0.697 | 88.07 ± 3.22 | 86.02 ± 4.93 | 91.42 ± 2.28 |

written to E:\Downloads\researchpaper\results
