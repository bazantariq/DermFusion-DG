### Table 4.9: RQ4 – External and held-out performance (DermFusion-DG)

Note: Locked external datasets (MIDAS, SLICE-3D, DDI) were not available in the Kaggle runner. The P2 leave-one-dataset-out results serve as held-out evaluation on unseen collections.

| Dataset          | Type            |   Macro F1 | 95% CI           |   ROC-AUC |     n |
|:-----------------|:----------------|-----------:|:-----------------|----------:|------:|
| P1 Internal Test | Internal        |     0.5899 | [0.5774, 0.6233] |    0.9287 |  5466 |
| BCN20000         | Held-out (LODO) |     0.3928 | —                |    0.8558 | 12413 |
| HAM10000         | Held-out (LODO) |     0.5033 | —                |    0.9177 | 10015 |
| ISIC-other       | Held-out (LODO) |     0.6161 | —                |    0.8092 |  2903 |
| PAD-UFES-20      | Held-out (LODO) |     0.1316 | —                |    0.6207 |  2298 |
