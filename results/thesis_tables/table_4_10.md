# Table 4.10: RQ4 – Calibration and Uncertainty

ECE = Expected Calibration Error (15 bins); MC-ECE = Monte Carlo dropout ECE; Brier = multi-class Brier score; H = predictive entropy. MC dropout metrics available only for DermFusion-DG and No DG (models with dropout-based inference). Values averaged over 2 seeds where available; ± denotes seed std.

| Model | ECE | MC-ECE | Brier | Mean Entropy | Error-AUC | H(correct) | H(wrong) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DermFusion-DG | 0.0826 ± 0.0046 | 0.0746 ± 0.0047 | 0.3870 ± 0.0158 | 0.5716 | 0.7774 | 0.4696 | 0.8510 |
| No DG | 0.0613 ± 0.0085 | 0.0534 ± 0.0090 | 0.3873 ± 0.0214 | 0.6342 | 0.7956 | 0.5216 | 0.9334 |
| Impute Zero | 0.0866 ± 0.0407 | — | 0.4078 ± 0.0271 | — | — | — | — |
| Early Fusion | 0.1384 ± 0.0047 | — | 0.3879 ± 0.0025 | — | — | — | — |
| Late Fusion | 0.0648 ± 0.0473 | — | 0.3889 ± 0.0148 | — | — | — | — |
| Image Only | 0.1222 ± 0.0117 | — | 0.4012 ± 0.0073 | — | — | — | — |
