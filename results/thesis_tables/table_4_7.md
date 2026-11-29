### Table 4.7: RQ3 – Leave-one-dataset-out macro F1 and source-to-unseen gap

P1 source macro F1 (DermFusion-DG): 0.5899

| Held-out Domain   | Variant       |   Macro F1 |    AUC |   Source→Unseen Gap |
|:------------------|:--------------|-----------:|-------:|--------------------:|
| BCN20000          | dermfusion_dg |     0.3928 | 0.8558 |             -0.1971 |
| HAM10000          | dermfusion_dg |     0.5033 | 0.9177 |             -0.0866 |
| ISIC-other        | dermfusion_dg |     0.6161 | 0.8092 |              0.0262 |
| PAD-UFES-20       | dermfusion_dg |     0.1316 | 0.6207 |             -0.4583 |
| BCN20000          | impute_zero   |     0.3819 | 0.8466 |             -0.208  |
| HAM10000          | impute_zero   |     0.5129 | 0.923  |             -0.077  |
| ISIC-other        | impute_zero   |     0.6154 | 0.8061 |              0.0255 |
| BCN20000          | no_dg         |     0.3678 | 0.85   |             -0.2221 |
| HAM10000          | no_dg         |     0.3955 | 0.903  |             -0.1944 |
| ISIC-other        | no_dg         |     0.6406 | 0.8352 |              0.0507 |
| PAD-UFES-20       | no_dg         |     0.1803 | 0.6096 |             -0.4096 |
