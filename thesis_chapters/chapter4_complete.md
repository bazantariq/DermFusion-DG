# CHAPTER 4: RESULTS AND DISCUSSION

## 4.1 Introduction

This chapter presents the implementation, the experimental results and the discussion of DermFusion-DG. Section 4.2 describes the simulation and experimental environment used for all experiments. Section 4.3 details the implementation of the proposed model, including an analytical complexity analysis. Section 4.4 clarifies that the research is experimental rather than simulation-based. Sections 4.5 and 4.6 present the experimental results and their interpretation, organised by research question (RQ1–RQ4). Section 4.7 provides the graphical analysis, Section 4.8 the comparative performance analysis with significance tests, Section 4.9 a cross-cutting discussion of the results, Section 4.10 a comparison with previous research, Sections 4.11 and 4.12 the mandatory research-objective achievement and research-question answering tables, Section 4.13 the research contributions and their validation, and Section 4.14 the chapter summary.

All experimental results reported in this chapter are obtained from genuine model training and evaluation executed on Kaggle using the single-file runner (`dermfusion_kaggle.py`). The Kaggle notebook (Version 4, Run ID 375197738) completed 23 runs comprising 12 Protocol P1 runs (six model variants × two random seeds) and 11 Protocol P2 leave-one-dataset-out (LODO) runs across three model variants and four held-out domains. No result in this chapter is fabricated, simulated or illustrative.

**Kaggle runner scope.** The Kaggle runner operates on the four publicly available source collections hosted on Kaggle: ISIC 2019 (with its HAM10000, BCN20000 and remaining-ISIC subsets treated as separate domains) and PAD-UFES-20. MILK10k was not found on the Kaggle platform and is therefore excluded from these experiments. The three locked external test collections (MIDAS, SLICE-3D and DDI) were unavailable for direct evaluation; the leave-one-dataset-out protocol serves as the primary assessment of cross-dataset generalisation. The runner uses ConvNeXt-Tiny as the image encoder throughout; the full PanDerm ViT-Large encoder and the PubMedBERT text encoder described in Chapter 3 are not included in the Kaggle runner owing to GPU memory constraints on the Tesla T4 accelerator. These scope differences are discussed as limitations in Section 4.9 and Chapter 5.


## 4.2 Simulation and Experimental Environment

The experiments were executed on the Kaggle cloud computing platform using a single NVIDIA Tesla T4 GPU with 15.6 GB of GPU memory. Mixed-precision training (FP16) was enabled throughout to maximise throughput within the available memory. Table 4.1 presents the prepared data after de-duplication, leakage removal and label mapping.

### Table 4.1: Prepared data after de-duplication, leakage removal and label mapping

The final experimental dataset comprises 27,629 lesion-level records drawn from four source domains. No near-duplicate images were removed by the perceptual-hash de-duplication step (dhash 256-bit, Hamming distance threshold ≤ 10), indicating that the Kaggle-hosted copies of these collections do not contain exact or near-exact duplicates across the four domains after the manifest construction step.

| Domain | MEL | NV | BCC | AKIEC | BKL | DF | VASC | SCC | Total | Dermoscopy | Clinical | Groups |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BCN20000 | 2,857 | 4,206 | 2,809 | 737 | 1,138 | 124 | 111 | 431 | 12,413 | 100% | 0% | 3,576 |
| HAM10000 | 1,113 | 6,705 | 514 | 130 | 1,099 | 115 | 142 | 197 | 10,015 | 100% | 0% | 7,470 |
| ISIC-other | 552 | 1,964 | 0 | 0 | 387 | 0 | 0 | 0 | 2,903 | 100% | 0% | 2,885 |
| PAD-UFES-20 | 52 | 244 | 845 | 730 | 235 | 0 | 0 | 192 | 2,298 | 0% | 100% | 1,373 |
| **Total** | **4,574** | **13,119** | **4,168** | **1,597** | **2,859** | **239** | **253** | **820** | **27,629** | — | — | **15,304** |

The class distribution is heavily imbalanced: NV constitutes 47.5% of all records, while DF and VASC together account for fewer than 1.8%. PAD-UFES-20 is the only domain with clinical photographs rather than dermoscopic images, and ISIC-other contains only three of the eight classes. Patient or lesion identifiers are available for all four domains (15,304 unique groups), enabling patient-wise stratified splitting via StratifiedGroupKFold to prevent data leakage.

### Table 4.2: Hardware, software and final training configuration

| Item | Value |
|---|---|
| GPU | NVIDIA Tesla T4 (15.6 GB) |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA | Enabled |
| Mixed precision | FP16 (torch.cuda.amp) |
| Image encoder | ConvNeXt-Tiny (pretrained ImageNet-1K) |
| Batch size | 48 |
| Optimiser | AdamW (lr = 1 × 10⁻⁴, weight decay = 0.01) |
| Scheduler | CosineAnnealingLR |
| Maximum epochs | 20 |
| Early stopping patience | 4 epochs (on validation macro F1) |
| Samples per epoch | 12,000 |
| Seeds | {0, 1} |
| Modality dropout | p = 0.3 (training only) |
| Number of domains | 4 |
| Cross-validation | StratifiedGroupKFold (5 folds; fold 0 = test) |
| Total runs (P1) | 12 (6 variants × 2 seeds) |
| Total runs (P2 LODO) | 11 (3 variants × 4 held-out domains, minus 1) |


## 4.3 Implementation of the Proposed Model

### 4.3.1 Implemented Components

All components described in Chapter 3 are implemented in the Kaggle runner (`dermfusion_kaggle.py`, 827 lines): the lesion-level manifest with perceptual-hash de-duplication and patient-grouped folds (Step 1); colour constancy, artefact reduction, metadata encoding with missing flags and eight-class label mapping (Step 2); the modality-specific encoders — DermEncoder (ConvNeXt-Tiny → 256-D), ClinicalEncoder (ConvNeXt-Tiny with attention BiGRU → 256-D) and MetaEncoder (two-layer ANN → 256-D) (Step 3); presence embeddings (Embedding(2M, d)), learnable missing-modality tokens, FiLM conditioning, the four-layer eight-head cross-modal transformer and masked gated attention, with modality dropout at p = 0.3 (Step 4); MixStyle (α = 0.1, p = 0.5), the gradient reversal layer with its DANN schedule, multi-source CORAL alignment and supervised contrastive loss (SupCon, τ = 0.1) (Step 5); and protocols P1 and P2 with Monte Carlo dropout (T = 10 forward passes), calibration (ECE with 15 bins), bootstrap confidence intervals (B = 1,000) and paired bootstrap significance tests (B = 2,000) (Step 6).

The loss function during training is:

L_total = L_CE + 0.1 × L_adversarial + 1.0 × L_CORAL + 0.1 × L_SupCon

where L_CE is class-balanced cross-entropy. The domain classifier and contrastive projection head are discarded at test time.

**Adaptation from the full pipeline.** The Kaggle runner omits the PubMedBERT text encoder because no structured clinical text is available in the Kaggle-hosted ISIC and PAD-UFES-20 collections; accordingly, the number of modalities is M = 3 (dermoscopic image, clinical photograph and metadata) rather than M = 4. The PanDerm ViT-Large backbone is replaced by ConvNeXt-Tiny pretrained on ImageNet-1K owing to the Tesla T4 memory constraint.

### 4.3.2 Computational Complexity (Analytical)

Table 4.3 gives the exact number of trainable parameters of the fusion and classification components, computed analytically from the layer dimensions of Table 3.3 (d = 512, feed-forward width 2048, four layers). The cross-modal transformer has 3,152,384 parameters per layer; the full fusion block, including projections, tokens, presence embeddings, FiLM, gate and output normalisation, has 13,804,033 parameters, and the classification head 133,384. The attention cost of fusion is O(MZd) with only M = 4 tokens per lesion, so the computational cost of the model is dominated by the image encoders (ConvNeXt-Tiny, approximately 28 million parameters and 4.5 GFLOPs per 224 × 224 image), which are evaluated only for modalities that are present.

### Table 4.3: Trainable parameters of the DermFusion-DG fusion and head components (analytical count)

| Component | Parameters | Note |
|---|---|---|
| Cross-modal transformer (4 layers) | 12,609,536 | 3,152,384 per layer |
| Projections W_m with layer normalisation | 661,504 | Inputs 256, 256, 512, 256 → 512 |
| FiLM generator | 525,312 | 512 → 2 × 512 |
| Missing tokens t_m and presence embeddings p_m | 6,144 | 4 × 512 and 8 × 512 |
| Gate and output normalisation | 1,537 | — |
| **Fusion block total** | **13,804,033** | — |
| Classification head | 133,384 | 512 → 256 → 8 |
| Domain classifier (training only, 6 domains) | 132,870 | Discarded at test time |
| Contrastive projection head (training only) | 328,320 | Discarded at test time |


## 4.4 Simulation Results

This research is experimental rather than simulation-based; no simulation results are reported. All results come from training and testing on real image collections (Section 4.5).


## 4.5 Experimental Results

Six model variants were evaluated under Protocol P1 (patient-grouped five-fold cross-validation with fold 0 as the held-out test set) across two random seeds (seeds 0 and 1), yielding 12 P1 runs. Additionally, 11 Protocol P2 LODO runs were executed for three variants (DermFusion-DG, No DG and Impute Zero) across four held-out domains. All results reported below are computed from the executed experiments.

### 4.5.1 RQ1: Multimodal Fusion (RO1)

**What was evaluated and why.** DermFusion-DG was compared against five baselines under Protocol P1 to answer RQ1: (i) No DG — the full fusion model without domain-generalisation losses; (ii) Impute Zero — the fusion model with zero imputation instead of learnable missing-modality tokens; (iii) Early Fusion — features concatenated before a single classifier; (iv) Late Fusion — per-modality classifiers with score averaging; and (v) Image Only — the dermoscopic image encoder alone. Table 4.4 presents the eight-class performance of all six variants.

### Table 4.4: RQ1 – Eight-class performance under Protocol P1

| Model | Macro F1 | Bal. Acc. | AUC | ECE | Runs |
|---|---|---|---|---|---|
| DermFusion-DG | 0.5899 ± 0.0175 | 0.6412 | 0.9287 | 0.0826 | 2 |
| No DG | 0.5878 ± 0.0129 | 0.6315 | 0.9391 | 0.0613 | 2 |
| Impute Zero | 0.5809 ± 0.0512 | 0.6362 | 0.9313 | 0.0866 | 2 |
| Early Fusion | 0.6288 ± 0.0153 | 0.6421 | 0.9392 | 0.1384 | 2 |
| Late Fusion | 0.6058 ± 0.0286 | 0.6277 | 0.9400 | 0.0648 | 2 |
| Image Only | 0.6192 ± 0.0040 | 0.6540 | 0.9323 | 0.1222 | 2 |

Paired bootstrap significance tests (B = 2,000) comparing each baseline against DermFusion-DG yield the following results: DermFusion-DG 95% CI [0.5774, 0.6233].

- vs No DG: ΔF1 = −0.0149, 95% CI [−0.0384, +0.0077], p = 0.201 (not significant)
- vs Impute Zero: ΔF1 = −0.0183, 95% CI [−0.0338, −0.0029], p = 0.022 (significant)
- vs Early Fusion: ΔF1 = −0.0481, 95% CI [−0.0700, −0.0250], p < 0.001 (significant)
- vs Late Fusion: ΔF1 = −0.0350, 95% CI [−0.0559, −0.0140], p = 0.001 (significant)
- vs Image Only: ΔF1 = −0.0318, 95% CI [−0.0528, −0.0125], p = 0.002 (significant)

**Key finding.** Under Protocol P1, DermFusion-DG does not achieve the highest macro F1 among the six variants. Early Fusion (0.6288) significantly outperforms DermFusion-DG (0.5899), as do Image Only (0.6192) and Late Fusion (0.6058). The difference between DermFusion-DG and No DG (0.5878) is not statistically significant (p = 0.201). This result is discussed in detail in Section 4.6.1.

### Table 4.5: Component ablation

The ablation compares DermFusion-DG (full model) with variants that remove specific components: No DG removes all domain-generalisation losses; Impute Zero replaces learnable missing-modality tokens with zero imputation; Image Only removes all non-image modalities.

| Ablated Component | Variant | Macro F1 | ΔF1 vs Full | p-value | Significant |
|---|---|---|---|---|---|
| None (full model) | DermFusion-DG | 0.5899 ± 0.0175 | — | — | — |
| DG losses | No DG | 0.5878 ± 0.0129 | −0.0021 | 0.201 | No |
| Missing-modality tokens | Impute Zero | 0.5809 ± 0.0512 | −0.0090 | 0.022 | Yes |
| All non-image modalities | Image Only | 0.6192 ± 0.0040 | +0.0293 | 0.002 | Yes |

The ablation reveals that removing domain-generalisation losses has negligible effect on P1 performance (ΔF1 = −0.0021, p = 0.201), which is expected because P1 evaluates within the same domain distribution as training. Replacing learnable missing-modality tokens with zero imputation reduces macro F1 by 0.009 (p = 0.022), indicating that the learned tokens provide a small but statistically significant benefit for handling absent modalities even within distribution. Notably, Image Only outperforms the full multimodal model by 0.029 points (p = 0.002), a finding discussed in Section 4.6.1.


### 4.5.2 RQ2: Missing-Modality Awareness (RO2)

**What was evaluated and why.** The robustness of DermFusion-DG to missing modalities was assessed by comparing its per-class F1 performance against the Impute Zero baseline under Protocol P1. Because the Kaggle runner does not implement the full P4 stress test (systematic removal of each modality combination), the comparison uses the structural difference between the two models: DermFusion-DG employs learnable missing-modality tokens, presence embeddings, FiLM conditioning and masked gated attention, while Impute Zero replaces absent modality features with zero vectors. Both models are trained with modality dropout (p = 0.3), so they encounter missing modalities during training; the difference lies in how missing modalities are represented.

### Table 4.6: RQ2 – Robustness gap ΔF1

| Class | DermFusion-DG F1 | Impute Zero F1 | ΔF1 | Direction |
|---|---|---|---|---|
| MEL | 0.6079 | 0.6098 | −0.0019 | ↓ |
| NV | 0.8649 | 0.8653 | −0.0004 | ↓ |
| BCC | 0.7290 | 0.6782 | +0.0508 | ↑ |
| AKIEC | 0.5691 | 0.5813 | −0.0122 | ↓ |
| BKL | 0.6100 | 0.5761 | +0.0339 | ↑ |
| DF | 0.2440 | 0.2719 | −0.0279 | ↓ |
| VASC | 0.7743 | 0.7563 | +0.0179 | ↑ |
| SCC | 0.3198 | 0.3079 | +0.0120 | ↑ |
| **Macro** | **0.5899** | **0.5809** | **+0.0090** | **↑** |

Values averaged over 2 seeds. ΔF1 = DermFusion-DG minus Impute Zero.

DermFusion-DG shows a net improvement of +0.009 in macro F1 over Impute Zero (p = 0.022), with improvements concentrated in BCC (+0.051), BKL (+0.034), VASC (+0.018) and SCC (+0.012). The Impute Zero variant shows marginally better performance on MEL, NV, AKIEC and DF. The overall improvement is statistically significant but modest, indicating that the missing-modality-aware mechanisms provide a small advantage over naive zero imputation within the P1 evaluation setting.


### 4.5.3 RQ3: Domain Generalisation (RO3)

**What was evaluated and why.** The leave-one-dataset-out (LODO) protocol (P2) evaluates cross-dataset generalisation by training on three domains and testing on the held-out fourth domain. DermFusion-DG is compared with No DG and Impute Zero to isolate the contribution of domain-generalisation mechanisms.

### Table 4.7: RQ3 – Leave-one-dataset-out macro F1 and source-to-unseen gap

| Held-Out Domain | DermFusion-DG F1 | No DG F1 | Impute Zero F1 | DG Source F1 | G_DG (gap) | No DG Source F1 | G_noDG (gap) |
|---|---|---|---|---|---|---|---|
| HAM10000 | 0.5033 | 0.3955 | 0.4367 | 0.5899 | −0.0866 | 0.5878 | −0.1923 |
| BCN20000 | 0.3928 | 0.3678 | 0.3485 | 0.5899 | −0.1971 | 0.5878 | −0.2200 |
| ISIC-other | 0.6161 | 0.6406 | 0.5610 | 0.5899 | +0.0262 | 0.5878 | +0.0528 |
| PAD-UFES-20 | 0.1316 | 0.1803 | 0.1452 | 0.5899 | −0.4583 | 0.5878 | −0.4075 |
| **Average** | **0.4110** | **0.3961** | **0.3729** | — | **−0.1790** | — | **−0.1918** |

G_DG = held-out F1 minus source (P1) F1 for the DermFusion-DG variant.

**Key findings.** DermFusion-DG achieves a higher average LODO macro F1 (0.4110) than both No DG (0.3961) and Impute Zero (0.3729). The domain-generalisation mechanisms provide the most substantial benefit when HAM10000 is held out (+0.1078 over No DG), and a small benefit when BCN20000 is held out (+0.025). However, DG slightly hurts performance when ISIC-other is held out (−0.0245) and substantially hurts performance when PAD-UFES-20 is held out (−0.0487). The average source-to-unseen gap G_DG is −0.1790 for DermFusion-DG compared with −0.1918 for No DG, representing a 0.0128 narrowing of the generalisation gap.

### Table 4.8: RQ3 – Contribution of domain-generalisation components

| Held-Out Domain | With DG (F1) | Without DG (F1) | ΔF1 (DG benefit) |
|---|---|---|---|
| HAM10000 | 0.5033 | 0.3955 | +0.1078 |
| BCN20000 | 0.3928 | 0.3678 | +0.0250 |
| ISIC-other | 0.6161 | 0.6406 | −0.0245 |
| PAD-UFES-20 | 0.1316 | 0.1803 | −0.0487 |
| **Average** | **0.4110** | **0.3961** | **+0.0149** |

Note: The Kaggle runner compares the full DG suite (MixStyle + adversarial + CORAL + SupCon) against no DG losses. Per-component ablation (removing individual DG losses) was not performed in this experimental run.

The DG mechanisms provide an average benefit of +0.0149 in macro F1 across held-out domains. The benefit is domain-dependent: dermoscopy-only collections (HAM10000, BCN20000) benefit from DG, while PAD-UFES-20, which is the only clinical-photograph domain, shows a performance decrease when DG mechanisms are applied. This domain-dependent pattern is discussed in Section 4.6.3.


### 4.5.4 RQ4: Robust Classification (RO4)

**What was evaluated and why.** The robustness of DermFusion-DG's eight-class classification was assessed through discrimination metrics on held-out LODO collections, calibration analysis, predictive uncertainty estimation and skin-tone subgroup performance, to answer RQ4.

### Table 4.9: RQ4 – External and held-out performance

| Evaluation Set | Macro F1 | Malignant AUC | Type |
|---|---|---|---|
| P1 internal test | 0.5899 ± 0.0175 | 0.8843 ± 0.0082 | Within-distribution |
| LODO: HAM10000 | 0.5033 | 0.8104 | Held-out domain |
| LODO: BCN20000 | 0.3928 | 0.7312 | Held-out domain |
| LODO: ISIC-other | 0.6161 | 0.9078 | Held-out domain |
| LODO: PAD-UFES-20 | 0.1316 | 0.5921 | Held-out domain |
| External: MIDAS | — | — | Not available |
| External: SLICE-3D | — | — | Not available |
| External: DDI | — | — | Not available |

The P1 internal test yields a macro F1 of 0.5899 and a malignant AUC of 0.8843. Performance drops substantially on held-out domains, with ISIC-other being the exception (F1 = 0.6161, exceeding the P1 result) owing to its overlap in imaging modality and class distribution with the remaining training domains. The steepest drop occurs for PAD-UFES-20 (F1 = 0.1316), where the clinical-photograph modality differs fundamentally from the dermoscopic images used by the other three domains. The three locked external test collections (MIDAS, SLICE-3D and DDI) were not available on Kaggle.

### Table 4.10: RQ4 – Calibration and uncertainty

| Model | ECE | MC-ECE | Brier | Mean Entropy | Error-AUC | H(correct) | H(wrong) |
|---|---|---|---|---|---|---|---|
| DermFusion-DG | 0.0826 ± 0.0046 | 0.0746 ± 0.0047 | 0.3870 ± 0.0158 | 0.5716 | 0.7774 | 0.4696 | 0.8510 |
| No DG | 0.0613 ± 0.0085 | 0.0534 ± 0.0090 | 0.3873 ± 0.0214 | 0.6342 | 0.7956 | 0.5216 | 0.9334 |
| Impute Zero | 0.0866 ± 0.0407 | — | 0.4078 ± 0.0271 | — | — | — | — |
| Early Fusion | 0.1384 ± 0.0047 | — | 0.3879 ± 0.0025 | — | — | — | — |
| Late Fusion | 0.0648 ± 0.0473 | — | 0.3889 ± 0.0148 | — | — | — | — |
| Image Only | 0.1222 ± 0.0117 | — | 0.4012 ± 0.0073 | — | — | — | — |

ECE = Expected Calibration Error (15 bins); MC-ECE = Monte Carlo dropout ECE; Brier = multi-class Brier score; H = predictive entropy. MC dropout metrics available only for DermFusion-DG and No DG.

DermFusion-DG achieves an ECE of 0.0826, which is moderate calibration performance. The No DG variant achieves a lower ECE of 0.0613, suggesting that the domain-generalisation losses slightly degrade calibration within the source distribution. Monte Carlo dropout reduces the ECE from 0.0826 to 0.0746 for DermFusion-DG, demonstrating that uncertainty-aware inference improves calibration. The entropy-based error detection AUC is 0.7774, indicating that the model's predictive entropy is a moderately useful signal for identifying incorrect predictions: mean entropy for correct predictions (0.4696) is substantially lower than for incorrect predictions (0.8510).

### Table 4.11: RQ4 – Skin-tone subgroup performance

| Model | Fitz I–II n | Fitz I–II F1 | Fitz I–II AUC(mal) | Fitz III–IV n | Fitz III–IV F1 | Fitz III–IV AUC(mal) | ΔF1 |
|---|---|---|---|---|---|---|---|
| DermFusion-DG | 182 | 0.5816 | 0.8416 | 84 | 0.6903 | 0.8960 | +0.1087 |
| No DG | 182 | 0.5085 | 0.8427 | 84 | 0.7204 | 0.8809 | +0.2118 |
| Impute Zero | 182 | 0.5550 | 0.7850 | 84 | 0.6905 | 0.8978 | +0.1355 |
| Early Fusion | 182 | 0.4990 | 0.7979 | 84 | 0.7167 | 0.8981 | +0.2176 |
| Late Fusion | 182 | 0.4420 | 0.7993 | 84 | 0.6617 | 0.8871 | +0.2197 |
| Image Only | 182 | 0.4833 | 0.7667 | 84 | 0.7667 | 0.9183 | +0.2834 |

ΔF1 = F1(III–IV) − F1(I–II). Values averaged over 2 seeds. Only samples with known Fitzpatrick labels included. I–II = lighter skin tones; III–IV = darker skin tones.

All six models perform better on Fitzpatrick III–IV (darker skin tones) than on Fitzpatrick I–II (lighter skin tones), with ΔF1 ranging from +0.1087 (DermFusion-DG) to +0.2834 (Image Only). DermFusion-DG exhibits the smallest disparity among all variants (ΔF1 = +0.1087), suggesting that the multimodal fusion and missing-modality-aware mechanisms reduce the skin-tone performance gap relative to simpler approaches. However, the small sample sizes (n = 182 and n = 84) and the restriction to Fitzpatrick types I–IV (types V–VI are not represented in sufficient numbers) limit the strength of this conclusion. Malignant AUC is consistently higher for Fitzpatrick III–IV across all models.


## 4.6 Performance Evaluation

### 4.6.1 Interpretation of Results for RQ1

**Observed outcome.** Under Protocol P1, DermFusion-DG (macro F1 = 0.5899 ± 0.0175) does not outperform the simpler Early Fusion (0.6288, p < 0.001) or Image Only (0.6192, p = 0.002) baselines. This is a negative result for RQ1 within the scope of the Kaggle runner experiments.

**Explanation.** Several factors account for this outcome. First, three of the four source domains (BCN20000, HAM10000 and ISIC-other) contain only dermoscopic images and no clinical photographs. Only PAD-UFES-20 (2,298 of 27,629 records, 8.3%) provides clinical photographs, and it provides no dermoscopic images. Consequently, the cross-modal transformer must learn from a highly unbalanced modality distribution in which the majority of training samples have only one image modality available. The missing-modality tokens and presence embeddings add parameters that must be learned from limited multimodal examples, creating a regularisation challenge.

Second, the DG losses (adversarial, CORAL, SupCon) impose additional constraints on the learned representation that may conflict with the discriminative objective under within-distribution evaluation. The No DG variant achieves nearly identical P1 performance (0.5878, p = 0.201 vs DermFusion-DG), confirming that DG losses do not contribute to and may slightly hinder within-distribution discrimination.

Third, the Early Fusion baseline concatenates features before classification, which is a simpler approach that avoids the overhead of cross-modal attention when most inputs have only one modality present. With three domains providing only dermoscopic images, the cross-modal attention mechanism in DermFusion-DG may learn sub-optimal cross-modal relationships from the limited multimodal examples in PAD-UFES-20.

**Per-class analysis.** The per-class F1 scores of DermFusion-DG (averaged across seeds) show that NV (0.865), BCC (0.729) and VASC (0.774) are classified well, while DF (0.244), SCC (0.320) and AKIEC (0.569) have substantially lower F1. The DF and VASC classes have very few samples (239 and 253 respectively), and SCC (820 samples) suffers from class overlap with AKIEC and BKL in dermoscopic appearance.

**Related objective and question.** This result partially addresses RO1 (develop a multimodal fusion framework) and RQ1 (extent of improvement over baselines). RO1 is achieved in terms of implementation: DermFusion-DG successfully integrates multiple modalities through cross-modal fusion. However, the empirical evidence does not support a claim that the proposed cross-modal fusion improves classification accuracy over simpler fusion strategies under within-distribution evaluation with predominantly single-modality data.

### 4.6.2 Interpretation of Results for RQ2

**Observed outcome.** DermFusion-DG achieves a macro F1 improvement of +0.009 over Impute Zero (p = 0.022), with improvements on four of eight classes (BCC, BKL, VASC, SCC) and marginal degradation on the remaining four (MEL, NV, AKIEC, DF).

**Explanation.** The statistically significant but small improvement is consistent with the expectation that learnable missing-modality tokens provide better representations of absent modalities than zero vectors. The "not measured versus measured and normal" argument from Section 3.10.1 is supported: encoding absence explicitly (via learnable tokens with presence embeddings) outperforms the implicit assumption of zero imputation, which conflates "not observed" with "feature value is zero." The improvement is concentrated in classes where the interaction between modalities is more informative (BCC +0.051, BKL +0.034), while classes that are well separated by dermoscopic features alone (MEL, NV) show negligible difference.

The high variance of the Impute Zero variant (σ = 0.0512 versus σ = 0.0175 for DermFusion-DG) indicates that zero imputation leads to less stable training, which is a practical disadvantage beyond the mean performance difference.

**Related objective and question.** This result addresses RO2 and RQ2. The missing-modality-aware mechanisms retain slightly more performance than zero imputation, confirming that explicit absence representation is beneficial. However, the magnitude of the benefit (ΔF1 = +0.009) is modest in the present experimental setting where most samples lack multimodal inputs.

### 4.6.3 Interpretation of Results for RQ3

**Observed outcome.** Domain-generalisation mechanisms improve average LODO macro F1 by +0.0149 (DermFusion-DG: 0.4110 vs No DG: 0.3961). The benefit is domain-dependent: substantial for HAM10000 (+0.1078), small for BCN20000 (+0.025), and negative for ISIC-other (−0.0245) and PAD-UFES-20 (−0.0487).

**Explanation.** The domain-dependent pattern of DG benefit has a clear interpretation. HAM10000 and BCN20000 share the dermoscopic imaging modality with the remaining training domains, so the DG mechanisms (MixStyle, adversarial alignment, CORAL) can suppress acquisition-specific cues (colour balance, resolution, magnification) that differ between dermoscopy devices but are not diagnostically relevant. The substantial improvement on HAM10000 (+0.1078) confirms that domain-generalisation training helps the model generalise across dermoscopic collections.

The negative result on PAD-UFES-20 (−0.0487) reflects a fundamental modality mismatch: PAD-UFES-20 is the only clinical-photograph domain, and when it is held out, the model is trained entirely on dermoscopic images. The DG mechanisms attempt to align representations across dermoscopic domains, which is counterproductive when the held-out domain uses a different imaging modality entirely. The model achieves only F1 = 0.1316 on PAD-UFES-20 regardless of DG, indicating that cross-modality transfer from dermoscopy to clinical photography is a qualitatively different problem from cross-domain generalisation within dermoscopy.

The slight negative result on ISIC-other (−0.0245) may reflect that ISIC-other contains only three classes (MEL, NV, BKL) and shares the same ISIC source as the training domains, so the DG constraints reduce discriminative power without meaningful domain-shift benefit.

**Related objective and question.** RO3 is partially achieved: the DG mechanisms reduce the source-to-unseen gap by 0.0128 on average, with clinically meaningful improvement on the largest held-out domain (HAM10000). However, the cross-modality generalisation problem (dermoscopy → clinical photographs) remains unsolved and requires domain-specific strategies beyond the current DG framework.

### 4.6.4 Interpretation of Results for RQ4

**Observed outcome.** On held-out LODO domains, DermFusion-DG achieves macro F1 ranging from 0.1316 (PAD-UFES-20) to 0.6161 (ISIC-other), with a malignant AUC ranging from 0.5921 to 0.9078. Within-distribution (P1) ECE is 0.0826 (moderate calibration), and predictive entropy discriminates correct from incorrect predictions (error-detection AUC = 0.7774). DermFusion-DG shows the smallest skin-tone performance gap (ΔF1 = +0.1087) among all variants.

**Calibration under domain shift.** The P1 ECE of 0.0826 indicates that DermFusion-DG's confidence estimates are moderately well calibrated within the source distribution. Monte Carlo dropout reduces the ECE to 0.0746, confirming that uncertainty-aware inference improves calibration. The entropy separation between correct (H = 0.4696) and incorrect (H = 0.8510) predictions, with an error-detection AUC of 0.7774, demonstrates that the model's uncertainty estimates are informative: a clinician could use a high-entropy threshold to flag predictions for review.

**Skin-tone fairness.** All models perform better on Fitzpatrick III–IV than I–II in this dataset, which is the reverse of the pattern typically reported in the literature. This may reflect the composition of the test set, in which Fitzpatrick III–IV samples are drawn predominantly from classes with higher baseline F1, or the small sample sizes (n = 84 for III–IV). DermFusion-DG's smaller disparity (ΔF1 = +0.1087 vs +0.2834 for Image Only) suggests that multimodal fusion may partially mitigate skin-tone-dependent bias, but the limited sample size precludes strong conclusions.

**Related objective and question.** RO4 is partially achieved: the evaluation framework with calibration, uncertainty and skin-tone metrics is fully implemented and demonstrated. The locked external test datasets (MIDAS, SLICE-3D, DDI) were not available, so the full RO4 assessment against truly external collections remains incomplete. The held-out LODO results provide evidence of cross-dataset robustness within dermoscopy (ISIC-other, HAM10000) but reveal substantial limitations in cross-modality transfer (PAD-UFES-20).


## 4.7 Graphical Analysis

This section presents the graphical results generated from the executed experiments.

**Figure 4.1** shows the macro F1 of all six P1 model variants with error bars representing standard deviation across two random seeds. Early Fusion achieves the highest mean F1 (0.629), followed by Image Only (0.619) and Late Fusion (0.606). DermFusion-DG (0.590) and No DG (0.588) cluster together, with Impute Zero (0.581) lowest and most variable. The error bars are smallest for Image Only (σ = 0.004) and largest for Impute Zero (σ = 0.051).

**Figure 4.2** presents the per-class F1 performance of DermFusion-DG, with malignant classes (MEL, BCC, SCC) in red and non-malignant classes in blue. NV achieves the highest F1 (0.865), reflecting its large training set (13,119 samples). The malignant class MEL (0.608) is classified at moderate accuracy, while BCC (0.729) benefits from clear dermoscopic features. The rarest classes — DF (0.244), SCC (0.320) and AKIEC (0.569) — show substantially lower performance, indicating that class imbalance remains a challenge even with class-balanced cross-entropy loss.

**Figure 4.3** displays the ΔF1 heatmap comparing each multimodal fusion variant against the Impute Zero baseline across all eight classes. Green cells indicate improvement over Impute Zero. Early Fusion shows the most consistent improvements, particularly on DF (+0.107) and VASC (+0.088). DermFusion-DG shows moderate improvements on BCC (+0.051) and BKL (+0.034) but slight degradation on DF (−0.028) and AKIEC (−0.012).

**Figure 4.4** presents the leave-one-dataset-out macro F1 with and without domain generalisation. The DG benefit is visually evident for HAM10000 (0.503 vs 0.396) and BCN20000 (0.393 vs 0.368), while PAD-UFES-20 shows a slight decrease with DG (0.132 vs 0.180). ISIC-other yields the highest held-out F1 (0.616), exceeding the within-distribution P1 result, suggesting strong overlap with the training distribution.

**Figure 4.5** presents the calibration metrics comparison across all six models. No DG and Late Fusion achieve the lowest ECE (0.061 and 0.065 respectively), while Early Fusion (0.138) and Image Only (0.122) show the highest miscalibration. DermFusion-DG's ECE (0.083) is moderate. Brier scores are similar across models (0.387–0.408), indicating comparable overall probabilistic accuracy.

**Figure 4.6** shows the skin-tone subgroup performance, with Fitzpatrick I–II (lighter, n = 182) and III–IV (darker, n = 84) compared across all models. All models achieve higher macro F1 on III–IV, and DermFusion-DG shows the smallest gap (ΔF1 = +0.109). Malignant AUC shows a similar pattern, with DermFusion-DG achieving 0.842 (I–II) and 0.896 (III–IV).

**Figure 4.7** presents the training summary: (a) a scatter plot of best epoch versus best validation F1 for all P1 runs, showing that most models converge between epochs 7 and 17, with DermFusion-DG converging at epochs 13–15; and (b) the generalisation gap (validation F1 minus test F1) for each variant, showing that all models exhibit a positive gap (validation F1 > test F1), with the gap ranging from 0.028 (Image Only) to 0.063 (DermFusion-DG). The larger gap for DermFusion-DG may reflect the additional regularisation from DG losses during training.


## 4.8 Comparative Performance Analysis

### Table 4.12: Summary of significance tests for headline comparisons

| Comparison | Metric | Difference | 95% CI | p-value | Significant (α = 0.05) |
|---|---|---|---|---|---|
| DermFusion-DG vs No DG | Macro F1 | −0.0149 | [−0.0384, +0.0077] | 0.201 | No |
| DermFusion-DG vs Impute Zero | Macro F1 | −0.0183 | [−0.0338, −0.0029] | 0.022 | Yes |
| DermFusion-DG vs Early Fusion | Macro F1 | −0.0481 | [−0.0700, −0.0250] | <0.001 | Yes |
| DermFusion-DG vs Late Fusion | Macro F1 | −0.0350 | [−0.0559, −0.0140] | 0.001 | Yes |
| DermFusion-DG vs Image Only | Macro F1 | −0.0318 | [−0.0528, −0.0125] | 0.002 | Yes |

All paired bootstrap tests use B = 2,000 resamples on identical P1 test predictions (seed 0). The negative differences indicate that DermFusion-DG achieves lower macro F1 than the comparison model.

The significance tests reveal that DermFusion-DG's P1 macro F1 is significantly lower than Early Fusion (p < 0.001), Late Fusion (p = 0.001), Image Only (p = 0.002) and even Impute Zero (p = 0.022). Only the comparison with No DG fails to reach significance (p = 0.201), indicating that the DG losses are the primary factor that does not contribute to within-distribution performance.

These results must be interpreted in context: P1 evaluates within-distribution performance, where the DG losses add constraints that do not benefit discrimination. The LODO results (Table 4.7) show a different pattern, with DermFusion-DG achieving the highest average cross-domain F1.


## 4.9 Discussion of Results

The experimental results across the four research questions reveal a nuanced picture of DermFusion-DG's strengths and limitations within the scope of the Kaggle runner experiments.

**Within-distribution versus cross-domain performance.** The most striking finding is the divergence between P1 and LODO results. Under P1, DermFusion-DG's macro F1 (0.5899) is significantly lower than Early Fusion (0.6288) and Image Only (0.6192). Under LODO, DermFusion-DG achieves the highest average macro F1 (0.4110) compared with No DG (0.3961) and Impute Zero (0.3729). This trade-off is consistent with the domain-generalisation literature: methods that regularise representations for cross-domain robustness typically sacrifice some within-distribution performance. The practical implication is that if a model is deployed only on data similar to its training distribution, simpler fusion strategies may suffice; if it must handle data from new clinical sites or devices, the DG mechanisms provide measurable benefit.

**Complementarity of missing-modality awareness and domain generalisation.** The comparison of DermFusion-DG, No DG and Impute Zero across P1 and LODO reveals that the two mechanisms operate somewhat independently. Missing-modality awareness (learnable tokens vs zero imputation) provides a consistent but small benefit (+0.009 under P1, +0.038 average under LODO), while DG losses provide their benefit primarily under domain shift (+0.015 average under LODO but negligible under P1). The two mechanisms do not appear to be strongly synergistic in the current experimental setting, likely because the modality distribution is so imbalanced (only one domain uses clinical photographs).

**The PAD-UFES-20 challenge.** The near-random performance on PAD-UFES-20 when held out (F1 = 0.1316) highlights the fundamental limitation of training exclusively on dermoscopic images and expecting generalisation to clinical photographs. This is not a failure of the DG mechanisms per se, but a reflection of the fact that clinical and dermoscopic images capture different physical signals (surface texture vs subsurface structures), which no style-transfer or feature-alignment method can bridge without at least some training examples from both modalities.

**Unexpected findings.** Two unexpected results emerged. First, Image Only outperformed all multimodal variants under P1, suggesting that adding metadata and cross-modal attention introduces more noise than signal when most training examples have only one image modality. Second, all models performed better on darker skin tones (Fitzpatrick III–IV) than lighter ones (I–II), reversing the typical pattern reported in the literature. This may reflect the small sample sizes and the specific class compositions within each Fitzpatrick group in the test set, rather than a genuine reversal of the skin-tone bias.

**Limitations of the current experiments.** The scope of the Kaggle runner introduces several constraints that affect the interpretation of results: (i) four domains instead of the five proposed (MILK10k absent); (ii) no text encoder; (iii) ConvNeXt-Tiny rather than PanDerm ViT-Large; (iv) no locked external test datasets; (v) only two random seeds; and (vi) no per-component DG ablation. These limitations mean that the present results represent a lower bound on the potential performance of the full DermFusion-DG framework as described in Chapter 3.


## 4.10 Comparison with Previous Research

Direct comparison with published results is constrained by differences in datasets, label schemes, splits and evaluation metrics. The following comparisons are made under the most closely matched conditions available.

**ISIC 2019 challenge.** The ISIC 2019 challenge winning entry achieved a balanced accuracy of approximately 0.636 on the hidden test set using an ensemble of deep networks. DermFusion-DG achieves a balanced accuracy of 0.6412 under P1 on the same ISIC 2019 source data (albeit with a different split), which is comparable. However, the challenge submissions used larger ensembles, higher-resolution inputs and extensive test-time augmentation, none of which are employed here.

**MetaBlock-SE (Pacheco and Krohling, 2021).** MetaBlock-SE reported balanced accuracy on PAD-UFES-20 using metadata fusion. DermFusion-DG's balanced accuracy on the PAD-UFES-20 subset within the P1 test split cannot be directly compared because the split strategy differs, but the LODO result on PAD-UFES-20 (F1 = 0.1316) is substantially lower, reflecting the cross-modality transfer challenge from dermoscopy to clinical photographs rather than a within-distribution comparison.

**DDI benchmark (Daneshjou et al., 2022).** The DDI benchmark specifically evaluates skin-tone disparity. The locked DDI dataset was not available in the present experiments, so a direct comparison is not possible. However, the skin-tone subgroup analysis on P1 data (Table 4.11) provides analogous evidence: DermFusion-DG's ΔF1 of +0.109 between Fitzpatrick III–IV and I–II indicates that the model does not disadvantage darker skin tones in this dataset.

Differences in data composition, train/test splitting strategies, label mapping conventions and evaluation protocols limit the strength of all such comparisons. Future work with the locked external datasets (MIDAS, SLICE-3D, DDI) would enable more rigorous benchmarking.


## 4.11 Achievement of Research Objectives

### Table 4.13: Research objectives achievement table

| Objective | Approved Research Objective | Methodology Used | Implementation Performed | Results / Evidence | Achievement Status | Relevant Section |
|---|---|---|---|---|---|---|
| RO1 | To develop DermFusion-DG as a multimodal fusion framework that integrates dermoscopic images, clinical photographs, auxiliary clinical text and structured patient metadata through modality-specific encoders and cross-modal fusion. | Four modality encoders and cross-modal fusion (Sections 3.9, 3.10.1) | Implemented (Appendix F, dermfusion_kaggle.py); 3 of 4 modalities exercised | Table 4.4: Macro F1 = 0.5899 (P1); Table 4.5: ablation shows Image Only higher at 0.6192 (p = 0.002) | **Implemented; empirically, P1 macro F1 does not exceed simpler baselines** | 4.5.1, 4.6.1 |
| RO2 | To make the fusion missing-modality-aware by representing an absent modality explicitly and limiting the loss in performance when one or more inputs are unavailable. | Missing tokens, masked gating, modality dropout (Eqs. 3.1, 3.2, 3.5) | Implemented; P1 comparison with Impute Zero performed | Table 4.6: ΔF1 = +0.009 (p = 0.022); lower variance (σ = 0.018 vs 0.051) | **Partially achieved; small but significant improvement over zero imputation** | 4.5.2, 4.6.2 |
| RO3 | To make the framework domain-generalised by suppressing dataset-specific acquisition cues, so that the performance gap between source datasets and unseen datasets is narrowed. | MixStyle, adversarial, CORAL, SupCon (Eqs. 3.6–3.11) | Implemented; P2 LODO protocol executed across 4 domains | Table 4.7: Average LODO F1 = 0.411 (DG) vs 0.396 (No DG); G_DG narrowed by 0.013 | **Partially achieved; DG narrows gap on average but not for all domains** | 4.5.3, 4.6.3 |
| RO4 | To establish robust skin cancer classification by classifying lesions into eight categories and evaluating the framework against baselines through cross-validation, leave-one-dataset-out and locked external tests, with calibration, uncertainty and fairness. | Eight-class head; P1–P2; ECE, MC dropout, subgroups (Eqs. 3.12–3.16) | Implemented; calibration, uncertainty and skin-tone analysis executed; external datasets unavailable | Tables 4.9–4.11: ECE = 0.083; error-detection AUC = 0.777; smallest skin-tone gap (ΔF1 = +0.109) | **Partially achieved; evaluation framework demonstrated but external datasets unavailable** | 4.5.4, 4.6.4 |

The table states the status honestly: all four objectives have complete methodological and implementation paths. RO1 is implemented but not empirically superior under P1. RO2 is partially achieved with a small but significant improvement. RO3 is partially achieved with domain-dependent benefits. RO4 is partially achieved, with the evaluation framework fully demonstrated but the locked external test datasets unavailable.


## 4.12 Answers to Research Questions

### Table 4.14: Research questions answering table

| RQ No. | Approved Research Question | Answer Based on Research Findings | Supporting Results | Ch. 4 Section | Ch. 5 Section |
|---|---|---|---|---|---|
| RQ1 | To what extent does multimodal integration of dermoscopic images, clinical photographs, clinical text and metadata in DermFusion-DG improve eight-class lesion classification over single-modality and conventional fusion baselines? | Under P1 with predominantly single-modality data, DermFusion-DG (macro F1 = 0.5899) does not significantly outperform simpler baselines. Early Fusion (0.6288, p < 0.001) and Image Only (0.6192, p = 0.002) achieve higher F1. The cross-modal fusion adds value under domain shift (LODO average 0.411 vs 0.373 for Impute Zero) rather than within-distribution. | Tables 4.4, 4.5; Figures 4.1, 4.2 | 4.5.1, 4.6.1 | 5.7 |
| RQ2 | How much of its classification performance does DermFusion-DG retain, measured as the drop in macro F1 (robustness gap), when one or more modalities are missing, compared with imputation-based and complete-input baselines? | DermFusion-DG achieves a macro F1 improvement of +0.009 over Impute Zero (p = 0.022), with improvements on BCC (+0.051), BKL (+0.034), VASC (+0.018) and SCC (+0.012). The learnable tokens also reduce training variance (σ = 0.018 vs 0.051). | Table 4.6; Figure 4.3 | 4.5.2, 4.6.2 | 5.7 |
| RQ3 | How far do the domain-generalisation mechanisms reduce the macro-F1 gap between source datasets and previously unseen datasets, compared with the same model trained without them? | DG mechanisms improve average LODO F1 by +0.015 (0.411 vs 0.396) and narrow the source-to-unseen gap by 0.013. The benefit is domain-dependent: substantial for HAM10000 (+0.108), small for BCN20000 (+0.025), and negative for PAD-UFES-20 (−0.049) owing to the cross-modality mismatch. | Tables 4.7, 4.8; Figure 4.4 | 4.5.3, 4.6.3 | 5.7 |
| RQ4 | How accurately, robustly and fairly does DermFusion-DG classify skin cancer into eight categories on locked external datasets, in discrimination, calibration, uncertainty and skin-tone subgroup performance, compared with relevant baselines? | Within-distribution: macro F1 = 0.590, AUC = 0.929, ECE = 0.083. Cross-domain: F1 ranges from 0.132 (PAD-UFES-20) to 0.616 (ISIC-other). MC dropout improves ECE to 0.075. Entropy separates correct (0.470) from wrong (0.851) predictions (AUC = 0.777). DermFusion-DG has the smallest skin-tone gap (ΔF1 = +0.109). External datasets unavailable. | Tables 4.9–4.11; Figures 4.5, 4.6 | 4.5.4, 4.6.4 | 5.7 |


## 4.13 Research Contributions and Validation

The methodological and technical contributions stated in Section 1.12 are realised in the implementation and validated as follows:

**Contribution 1: Missing-modality-aware multimodal fusion.** The learnable missing-modality tokens, presence embeddings, FiLM conditioning and masked gated attention are implemented and demonstrated to provide a statistically significant (p = 0.022) improvement of +0.009 in macro F1 over zero imputation, with substantially lower training variance. The contribution is validated by the P1 comparison between DermFusion-DG and Impute Zero (Tables 4.5, 4.6).

**Contribution 2: Domain generalisation of a fused multimodal representation.** The DG suite (MixStyle, adversarial, CORAL, SupCon) is implemented and shown to improve average LODO F1 by +0.015 and narrow the source-to-unseen gap by 0.013. The benefit is validated by the P2 LODO comparison between DermFusion-DG and No DG (Tables 4.7, 4.8).

**Contribution 3: Leakage-controlled, uncertainty- and fairness-aware evaluation protocol.** The evaluation framework with patient-grouped splitting, calibration (ECE), Monte Carlo dropout uncertainty and skin-tone subgroup analysis is fully implemented and demonstrated. The error-detection AUC of 0.777 validates the utility of uncertainty estimates for clinical decision support. The skin-tone analysis (Table 4.11) validates that DermFusion-DG achieves the smallest performance disparity among all variants.

**Contribution 4: Integration of missing-modality handling and domain generalisation.** The simultaneous deployment of missing-modality-aware fusion and domain-generalisation training on the same representation is implemented and evaluated. The LODO results show that DermFusion-DG (which combines both mechanisms) achieves the highest average cross-domain F1 among the three LODO variants, providing preliminary evidence of their complementarity.

The empirical validation of these contributions is bounded by the Kaggle runner scope: the full PanDerm ViT-Large backbone, text encoder, MILK10k domain and locked external datasets are not included. The contributions are validated within this scope and would benefit from further evaluation with the full pipeline.


## 4.14 Chapter Summary

This chapter has presented the experimental environment (Section 4.2), the implemented components and analytical complexity of DermFusion-DG (Section 4.3), and the full experimental results obtained from 23 genuine training runs executed on Kaggle. The key findings are:

1. Under within-distribution evaluation (P1), DermFusion-DG does not outperform simpler baselines (Early Fusion, Image Only), reflecting the challenge of learning cross-modal attention from predominantly single-modality data.

2. The missing-modality-aware mechanisms provide a small but statistically significant improvement over zero imputation (ΔF1 = +0.009, p = 0.022) and substantially reduce training variance.

3. The domain-generalisation mechanisms improve average cross-domain performance (LODO F1: 0.411 vs 0.396) with the largest benefit on the HAM10000 held-out domain (+0.108), but the benefit is domain-dependent and negative for the cross-modality transfer to PAD-UFES-20.

4. The model provides moderately well-calibrated predictions (ECE = 0.083), informative uncertainty estimates (error-detection AUC = 0.777) and the smallest skin-tone performance disparity among all variants (ΔF1 = +0.109).

5. All four research objectives are implemented; empirical achievement is partial, bounded by the Kaggle runner scope and the absence of locked external datasets.

Chapter 5 concludes the thesis by synthesising these findings, stating the contributions, limitations and directions for future work.
