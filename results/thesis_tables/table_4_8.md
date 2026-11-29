### Table 4.8: RQ3 – Contribution of domain-generalisation components

Note: In the Kaggle runner, the full DG bundle (MixStyle + adversarial + CORAL + SupCon) is compared against the no-DG variant. Individual component ablations require the full pipeline.

| Held-out Domain   |   With DG (F1) |   Without DG (F1) |   Δ (DG − No DG) |
|:------------------|---------------:|------------------:|-----------------:|
| BCN20000          |         0.3928 |            0.3678 |           0.025  |
| HAM10000          |         0.5033 |            0.3955 |           0.1078 |
| ISIC-other        |         0.6161 |            0.6406 |          -0.0245 |
| PAD-UFES-20       |         0.1316 |            0.1803 |          -0.0487 |
| **Average**       |         0.4109 |            0.3961 |           0.0149 |
