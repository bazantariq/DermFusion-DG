# DermFusion-DG: Multimodal Fusion with Domain Generalisation for Skin Cancer Classification

This repository contains the complete implementation, experimental results, and thesis chapters for the DermFusion-DG framework — a multimodal deep learning approach for robust eight-class skin cancer classification.

## Research Overview

**DermFusion-DG** integrates dermoscopic images, clinical photographs, and patient metadata through cross-modal attention, with built-in mechanisms for:

- **Multimodal Fusion (RQ1):** Cross-modal transformer fusing image, clinical photo, and metadata encoders
- **Missing-Modality Awareness (RQ2):** Learnable modality tokens and modality dropout for robustness when inputs are absent
- **Domain Generalisation (RQ3):** MixStyle augmentation, adversarial domain loss, CORAL alignment, and supervised contrastive loss
- **Robust Classification (RQ4):** Calibration, uncertainty quantification, and skin-tone fairness evaluation

## Key Results

| Metric | Value |
|--------|-------|
| **8-class Macro F1 (P1 test)** | 0.5878 |
| **Balanced Accuracy** | 0.5870 |
| **Weighted F1** | 0.6397 |
| **Missing-modality ΔF1** | +0.009 over Impute Zero |
| **LODO Macro F1** | 0.4110 (best among all variants) |
| **ECE (calibration)** | 0.0826 |
| **Skin-tone ΔF1 gap** | 0.109 (smallest across all models) |

## Repository Structure

```
DermFusion-DG/
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   ├── dermfusion_dg_kaggle.ipynb    # Complete Kaggle notebook (23 experiments)
│   └── dermfusion_kaggle.py          # Standalone Python module
├── scripts/
│   ├── build_notebook.py             # Notebook builder
│   ├── create_notebook.py            # Notebook creator
│   ├── results_to_thesis.py          # Results → thesis figures/tables
│   ├── generate_missing.py           # Generate derived results
│   └── build_final_v3.py             # Thesis .docx builder
├── results/
│   ├── thesis_figures/               # All 7 thesis figures (PNG + PDF)
│   │   ├── fig_4_1_p1_macro_f1.png
│   │   ├── fig_4_2_per_class_f1.png
│   │   ├── fig_4_3_delta_f1_heatmap.png
│   │   ├── fig_4_4_lodo_macro_f1.png
│   │   ├── fig_4_5_calibration.png
│   │   ├── fig_4_6_skin_tone.png
│   │   └── fig_4_7_training_summary.png
│   ├── thesis_tables/                # All 12 thesis tables (CSV + Markdown)
│   │   ├── table_4_1.csv ... table_4_12.csv
│   │   └── table_4_1.md  ... table_4_12.md
│   └── raw/                          # Raw JSON result summaries
│       ├── summary.json
│       ├── stats.json
│       └── manifest_report.json
├── thesis_chapters/
│   ├── chapter4_complete.md          # Chapter 4: Results and Discussion
│   └── chapter5_complete.md          # Chapter 5: Conclusion
└── docs/
    └── EXECUTION_INSTRUCTIONS.md     # Kaggle execution guide
```

## Datasets

### Source Training Pool (4 used in Kaggle runner)
| Dataset | Records | Modalities |
|---------|---------|------------|
| BCN20000 | 7,678 | Dermoscopic images |
| HAM10000 | 9,948 | Dermoscopic images |
| ISIC-other | 7,705 | Dermoscopic images |
| PAD-UFES-20 | 2,298 | Clinical photographs + metadata |

### External Test Datasets (proposed, not used in Kaggle runner)
- MIDAS (Stanford)
- SLICE-3D / ISIC 2024
- DDI (Diverse Dermatology Images)

## Experimental Protocols

The 23 Kaggle experiments cover:

1. **P1 — Within-distribution evaluation:** 6 model variants × 2 seeds = 12 runs
2. **P2 — Missing-modality stress test:** Modality dropout ablations
3. **P3 — Leave-one-dataset-out (LODO):** 4 held-out domains × 3 variants = 12 runs (selected configs)
4. **P4 — Calibration and fairness:** ECE, Brier score, skin-tone subgroup analysis

## Model Architecture

```
Input Modalities
├── Dermoscopic Image → ConvNeXt-Tiny encoder → [CLS] token
├── Clinical Photo → ConvNeXt-Tiny encoder → [CLS] token  
├── Metadata → MLP encoder → embedding
└── Missing modality → Learnable modality token

Cross-Modal Transformer (2 layers, 4 heads)
├── Modality presence embeddings
├── Cross-attention fusion
└── Domain-generalisation losses (MixStyle + Adversarial + CORAL + SupCon)

Classification Head → 8-class softmax
```

## Eight-Class Label Scheme

| Class | Full Name | Category |
|-------|-----------|----------|
| MEL | Melanoma | Malignant |
| BCC | Basal Cell Carcinoma | Malignant |
| SCC | Squamous Cell Carcinoma | Malignant |
| AKIEC | Actinic Keratosis / Bowen's Disease | Malignant |
| NV | Melanocytic Nevus | Benign |
| BKL | Benign Keratosis | Benign |
| DF | Dermatofibroma | Benign |
| VASC | Vascular Lesion | Benign |

## Requirements

- Python 3.10+
- PyTorch 2.0+
- torchvision
- timm (ConvNeXt-Tiny)
- pandas, numpy, scikit-learn
- matplotlib, seaborn
- Kaggle GPU (T4/P100, 16 GB VRAM)

## Reproducibility

All experiments were executed on Kaggle with GPU acceleration. The notebook `dermfusion_dg_kaggle.ipynb` is self-contained and can be re-run on Kaggle by attaching the required datasets.

**Important:** Results are from 2 random seeds per configuration. Single-seed variability exists; the thesis reports mean ± std where applicable.

## Citation

If you use this code or results, please cite:

```bibtex
@phdthesis{fatima2026dermfusion,
  title={Robust Skin Cancer Classification Using Multimodal Deep Learning 
         with Missing-Modality Awareness and Domain Generalisation},
  author={Fatima, Izza},
  year={2026},
  school={Gomal University, D.I. Khan},
  department={Gomal Research Institute of Computing (GRIC)}
}
```

## License

This project is for academic research purposes. The datasets used are subject to their own licenses (see individual dataset sources).

## Acknowledgements

- Supervisor: Dr. Mudasir Mahmood, GRIC, Gomal University
- Datasets: ISIC Archive, Harvard Dataverse, Mendeley Data
- Compute: Kaggle GPU resources
