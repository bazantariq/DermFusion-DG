# Table 4.11: RQ4 – Skin-Tone Subgroup Performance

Macro F1 and malignant-vs-benign AUC stratified by Fitzpatrick skin type. I–II = lighter skin tones; III–IV = darker skin tones. ΔF1 = F1(III–IV) − F1(I–II); positive values indicate better performance on darker tones. Values averaged over 2 seeds. Only samples with known Fitzpatrick labels are included.

| Model | Fitz I–II n | Fitz I–II F1 | Fitz I–II AUC(mal) | Fitz III–IV n | Fitz III–IV F1 | Fitz III–IV AUC(mal) | ΔF1 (III–IV minus I–II) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DermFusion-DG | 182 | 0.5816 | 0.8416 | 84 | 0.6903 | 0.8960 | +0.1087 |
| No DG | 182 | 0.5085 | 0.8427 | 84 | 0.7204 | 0.8809 | +0.2118 |
| Impute Zero | 182 | 0.5550 | 0.7850 | 84 | 0.6905 | 0.8978 | +0.1355 |
| Early Fusion | 182 | 0.4990 | 0.7979 | 84 | 0.7167 | 0.8981 | +0.2176 |
| Late Fusion | 182 | 0.4420 | 0.7993 | 84 | 0.6617 | 0.8871 | +0.2197 |
| Image Only | 182 | 0.4833 | 0.7667 | 84 | 0.7667 | 0.9183 | +0.2834 |
