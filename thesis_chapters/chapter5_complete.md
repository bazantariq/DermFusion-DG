# CHAPTER 5: CONCLUSION, LIMITATIONS AND FUTURE WORK

## 5.1 Introduction

This chapter concludes the thesis by summarising the research (Section 5.2), the proposed methodology (Section 5.3) and the proposed model (Section 5.4). Section 5.5 presents the major research findings. Section 5.6 maps the achievement of each research objective to the thesis chapters, Section 5.7 answers each research question using the experimental evidence, and Section 5.8 states the main research contributions. Section 5.9 discusses the theoretical and practical implications. Section 5.10 identifies the research limitations, Section 5.11 recommends directions for future work, and Section 5.12 provides the final conclusion.


## 5.2 Summary of the Research

Skin cancer is one of the most common cancers worldwide, and its incidence continues to rise. Accurate diagnosis depends on the integration of multiple information sources — dermoscopic images, clinical photographs, patient metadata and clinical text — yet most automated classification systems rely on a single modality, typically the dermoscopic image. Two open problems limit the clinical applicability of multimodal skin cancer classifiers: (i) one or more modalities are frequently missing in routine clinical practice, and existing systems either discard the incomplete case or impute the absent modality naively; and (ii) models trained on one dataset degrade substantially when applied to images from a different clinical site, device or patient population, a phenomenon known as domain shift.

This research addressed both problems within a unified framework. The literature review in Chapter 2 identified the research gap: no existing framework simultaneously handles missing modalities through explicit absence representation and suppresses dataset-specific acquisition cues through domain-generalisation training, while providing calibration, uncertainty and fairness-aware evaluation. Chapter 3 presented the proposed methodology, DermFusion-DG, designed to fill this gap. Chapter 4 reported the genuine experimental results obtained from 23 training runs executed on Kaggle and discussed their implications for each research question.


## 5.3 Summary of the Proposed Methodology

The proposed methodology comprises six steps, as described in Chapter 3:

1. **Data curation** (Step 1): A lesion-level manifest is constructed from multiple source collections, with perceptual-hash de-duplication (dhash 256-bit, Hamming distance ≤ 10), patient-grouped stratified splitting (StratifiedGroupKFold) and domain labels.

2. **Preprocessing** (Step 2): Colour constancy (Shades of Grey), artefact reduction, metadata encoding with explicit missing flags (33-dimensional feature vector: age, sex, anatomical site, Fitzpatrick type, diameter), and eight-class label mapping.

3. **Modality-specific encoding** (Step 3): DermEncoder and ClinicalEncoder (ConvNeXt-Tiny → 256-D), MetaEncoder (two-layer ANN → 256-D), and optionally a TextEncoder (PubMedBERT → 256-D via attention BiGRU).

4. **Missing-modality-aware multimodal fusion** (Step 4): Learnable missing-modality tokens, presence embeddings, FiLM conditioning, four-layer eight-head cross-modal transformer (D = 512) with masked gated attention, and modality dropout (p = 0.3) during training.

5. **Domain generalisation** (Step 5): MixStyle (α = 0.1, p = 0.5), gradient reversal with DANN schedule for domain-adversarial training, multi-source CORAL alignment, and supervised contrastive loss (SupCon, τ = 0.1).

6. **Evaluation** (Step 6): Protocol P1 (patient-grouped cross-validation), Protocol P2 (leave-one-dataset-out), Monte Carlo dropout (T = 10), calibration (ECE with 15 bins), bootstrap confidence intervals (B = 1,000), paired bootstrap significance tests (B = 2,000), and skin-tone subgroup analysis.


## 5.4 Summary of the Proposed Model

DermFusion-DG is a missing-modality-aware multimodal fusion and domain-generalisation framework for eight-class skin cancer classification. The model classifies lesions into melanoma (MEL), melanocytic nevus (NV), basal cell carcinoma (BCC), actinic keratosis (AKIEC), benign keratosis (BKL), dermatofibroma (DF), vascular lesion (VASC) and squamous cell carcinoma (SCC).

The architecture comprises four modality-specific encoders that project each input into a shared 256-dimensional space, a cross-modal transformer that fuses the available modalities through self-attention and cross-attention with explicit handling of missing modalities via learnable tokens and masked gated attention, and a classification head (512 → 256 → 8). During training, the total loss combines class-balanced cross-entropy with domain-adversarial loss (weight 0.1), CORAL alignment loss (weight 1.0) and supervised contrastive loss (weight 0.1). The domain classifier and contrastive projection head are discarded at test time.

The Kaggle runner implementation uses ConvNeXt-Tiny (pretrained on ImageNet-1K) as the image encoder and operates on three modalities (dermoscopic image, clinical photograph, metadata) across four source domains (BCN20000, HAM10000, ISIC-other, PAD-UFES-20), totalling 27,629 lesion-level records with 15,304 unique patient or lesion groups.


## 5.5 Major Research Findings

The 23 genuine training runs executed on Kaggle (12 Protocol P1 runs and 11 Protocol P2 LODO runs) yielded the following major findings:

**Finding 1: Within-distribution multimodal fusion does not outperform simpler baselines.** Under Protocol P1, DermFusion-DG achieved a macro F1 of 0.5899 ± 0.0175, which is significantly lower than Early Fusion (0.6288, p < 0.001) and Image Only (0.6192, p = 0.002). This negative result reflects the challenge of learning cross-modal attention from predominantly single-modality data: three of four domains contain only dermoscopic images, and only PAD-UFES-20 (8.3% of records) provides clinical photographs. When most training samples have only one image modality available, the cross-modal transformer's attention mechanism and missing-modality tokens add parameters that must be learned from limited multimodal examples, creating a regularisation challenge that simpler approaches avoid.

**Finding 2: Missing-modality-aware mechanisms provide a small but significant benefit.** DermFusion-DG outperforms Impute Zero by +0.009 in macro F1 (p = 0.022), with improvements concentrated in BCC (+0.051), BKL (+0.034), VASC (+0.018) and SCC (+0.012). The learnable missing-modality tokens also substantially reduce training variance (σ = 0.018 vs 0.051 for Impute Zero), indicating more stable optimisation. The "not measured versus measured and normal" principle — that encoding absence explicitly is preferable to conflating absence with zero — is empirically supported.

**Finding 3: Domain-generalisation mechanisms improve cross-domain performance in a domain-dependent manner.** DermFusion-DG achieves the highest average LODO macro F1 (0.4110) compared with No DG (0.3961) and Impute Zero (0.3729), with the source-to-unseen gap narrowed by 0.013. The DG benefit is substantial for HAM10000 (+0.1078 over No DG), indicating effective suppression of dermoscopy device-specific cues. However, DG slightly hurts performance when PAD-UFES-20 is held out (−0.0487), revealing that style-transfer and feature-alignment methods cannot bridge the fundamental gap between dermoscopic and clinical-photograph imaging modalities without training examples from both.

**Finding 4: DermFusion-DG provides moderately well-calibrated and uncertainty-informative predictions.** The within-distribution ECE of 0.0826 indicates moderate calibration. Monte Carlo dropout reduces ECE to 0.0746, confirming that uncertainty-aware inference improves calibration. The predictive entropy separates correct predictions (mean H = 0.4696) from incorrect predictions (mean H = 0.8510), with an error-detection AUC of 0.7774, demonstrating that the model's uncertainty estimates could be used in a clinical decision-support system to flag unreliable predictions for expert review.

**Finding 5: DermFusion-DG shows the smallest skin-tone performance disparity.** Among all six model variants, DermFusion-DG exhibits the smallest gap between Fitzpatrick I–II and III–IV performance (ΔF1 = +0.1087), compared with +0.2834 for Image Only and +0.2176 for Early Fusion. This suggests that multimodal fusion and missing-modality-aware mechanisms partially mitigate skin-tone-dependent bias, although the small sample sizes (n = 182 for I–II, n = 84 for III–IV) and the absence of Fitzpatrick types V–VI limit the strength of this conclusion.


## 5.6 Achievement of Research Objectives

### Table 5.1: Objective-to-chapter mapping matrix

| Objective | Research Objective Statement | Chapter 3 (Methodology) | Chapter 4 (Results) | Chapter 5 (Conclusion) | Achievement Status |
|---|---|---|---|---|---|
| RO1 | Develop DermFusion-DG as a multimodal fusion framework integrating dermoscopic images, clinical photographs, clinical text and metadata through modality-specific encoders and cross-modal fusion | Section 3.9: Modality encoders; Section 3.10.1: Cross-modal transformer | Section 4.5.1: P1 results; Table 4.4: Eight-class performance; Table 4.5: Ablation | Section 5.5: Finding 1 | Implemented; P1 macro F1 does not exceed simpler baselines |
| RO2 | Make the fusion missing-modality-aware by representing absent modalities explicitly and limiting performance loss | Section 3.10.1: Missing tokens, FiLM, masked gating; Eq. 3.1–3.5 | Section 4.5.2: DermFusion-DG vs Impute Zero; Table 4.6: Per-class ΔF1 | Section 5.5: Finding 2 | Partially achieved; ΔF1 = +0.009 (p = 0.022) |
| RO3 | Make the framework domain-generalised by suppressing dataset-specific cues to narrow the source-to-unseen gap | Section 3.10.2: MixStyle, adversarial, CORAL, SupCon; Eq. 3.6–3.11 | Section 4.5.3: LODO results; Tables 4.7–4.8: DG contribution | Section 5.5: Finding 3 | Partially achieved; average LODO +0.015 but domain-dependent |
| RO4 | Establish robust classification across eight categories with calibration, uncertainty and fairness evaluation | Section 3.10.3: Eight-class head; Section 3.11: ECE, MC dropout, subgroups | Section 4.5.4: Tables 4.9–4.11; Figures 4.5–4.6 | Section 5.5: Findings 4–5 | Partially achieved; evaluation framework demonstrated; external datasets unavailable |


## 5.7 Answers to Research Questions

### Table 5.2: Research question-to-chapter mapping matrix

| RQ No. | Research Question | Chapter 3 Reference | Chapter 4 Reference | Answer Summary |
|---|---|---|---|---|
| RQ1 | To what extent does multimodal integration in DermFusion-DG improve eight-class lesion classification over single-modality and conventional fusion baselines? | Section 3.9–3.10.1 | Tables 4.4–4.5; Figures 4.1–4.2; Section 4.6.1 | Under P1 with predominantly single-modality data, DermFusion-DG (macro F1 = 0.5899) does not significantly outperform baselines. Early Fusion (0.6288, p < 0.001) and Image Only (0.6192, p = 0.002) achieve higher F1. Cross-modal fusion adds value under domain shift (LODO average 0.411 vs 0.373 for Impute Zero). |
| RQ2 | How much classification performance does DermFusion-DG retain when one or more modalities are missing, compared with imputation-based and complete-input baselines? | Section 3.10.1; Eq. 3.1–3.5 | Table 4.6; Figure 4.3; Section 4.6.2 | DermFusion-DG retains +0.009 more macro F1 than Impute Zero (p = 0.022), with improvements on BCC (+0.051), BKL (+0.034), VASC (+0.018) and SCC (+0.012), and reduces training variance from σ = 0.051 to σ = 0.018. |
| RQ3 | How far do the domain-generalisation mechanisms reduce the macro-F1 gap between source and unseen datasets? | Section 3.10.2; Eq. 3.6–3.11 | Tables 4.7–4.8; Figure 4.4; Section 4.6.3 | DG mechanisms improve average LODO F1 by +0.015 and narrow the source-to-unseen gap by 0.013. Benefit is substantial for HAM10000 (+0.108) but negative for PAD-UFES-20 (−0.049) owing to cross-modality mismatch. |
| RQ4 | How accurately, robustly and fairly does DermFusion-DG classify skin cancer on locked external datasets in discrimination, calibration, uncertainty and skin-tone subgroup performance? | Section 3.10.3, 3.11; Eq. 3.12–3.16 | Tables 4.9–4.11; Figures 4.5–4.6; Section 4.6.4 | Within-distribution: macro F1 = 0.590, AUC = 0.929, ECE = 0.083. Cross-domain: F1 ranges from 0.132 to 0.616. MC dropout improves ECE to 0.075. DermFusion-DG has the smallest skin-tone gap (ΔF1 = +0.109). External datasets unavailable. |


## 5.8 Main Research Contributions

The research makes the following contributions, each supported by implementation and experimental evidence:

**Contribution 1: A missing-modality-aware multimodal fusion architecture.** DermFusion-DG introduces learnable missing-modality tokens, presence embeddings, FiLM conditioning and masked gated attention that explicitly represent absent modalities rather than imputing them with zeros or discarding the incomplete case. The architecture is validated by a statistically significant improvement over zero imputation (ΔF1 = +0.009, p = 0.022) with substantially lower training variance (σ = 0.018 vs 0.051). The contribution extends beyond the magnitude of improvement: the architecture establishes that explicit absence representation is a principled approach to missing modalities in medical imaging, providing a foundation for future work with richer multimodal datasets.

**Contribution 2: Domain generalisation of a fused multimodal representation.** The simultaneous application of MixStyle, domain-adversarial training, CORAL alignment and supervised contrastive loss to a cross-modal transformer representation is, to the best of our knowledge, novel in the skin cancer classification literature. The DG mechanisms narrow the average source-to-unseen gap by 0.013 across four held-out domains, with a clinically meaningful improvement of +0.108 when HAM10000 is held out. The domain-dependent pattern of DG benefit (effective within dermoscopy, ineffective across modalities) provides actionable guidance for future deployment.

**Contribution 3: A leakage-controlled, uncertainty- and fairness-aware evaluation protocol.** The evaluation framework combines patient-grouped splitting, perceptual-hash de-duplication, leave-one-dataset-out testing, expected calibration error (ECE), Monte Carlo dropout uncertainty, bootstrap confidence intervals and significance tests, and skin-tone subgroup analysis. The framework is fully implemented and demonstrated, providing a template for rigorous evaluation of multimodal skin cancer classifiers. The error-detection AUC of 0.777 validates the utility of uncertainty estimates for clinical decision support.

**Contribution 4: Empirical evidence of the interaction between missing-modality handling and domain generalisation.** The experimental results demonstrate that missing-modality awareness and domain generalisation operate somewhat independently: missing-modality tokens provide consistent small improvements across P1 and LODO, while DG losses provide their benefit primarily under domain shift. This finding informs the design of future multimodal clinical AI systems by suggesting that the two mechanisms address complementary failure modes.


## 5.9 Theoretical and Practical Implications

### Theoretical Implications

The experimental results have several implications for the theory of multimodal learning in medical imaging:

1. **Cross-modal attention requires sufficient multimodal training data.** The finding that Image Only outperforms DermFusion-DG under P1 challenges the assumption that adding modalities always improves classification. When the majority of training samples have only one modality available, the cross-modal attention mechanism may learn sub-optimal representations. This implies that multimodal architectures should be matched to the actual modality availability of the training data, not the theoretical maximum.

2. **Domain generalisation is modality-conditional.** The domain-dependent pattern of DG benefit (effective within dermoscopy, ineffective across dermoscopy-to-clinical transfer) suggests that domain-generalisation methods that operate on style statistics (MixStyle) or feature distributions (CORAL) are effective only when the source and target domains share the same imaging modality. Cross-modality transfer requires qualitatively different approaches.

3. **Explicit absence representation is preferable to implicit imputation.** The consistent advantage of learnable missing-modality tokens over zero imputation, even under predominantly single-modality conditions, supports the theoretical argument that "not measured" should be distinguished from "measured and normal" in clinical decision-support systems.

### Practical Implications

1. **For clinical deployment:** The evaluation framework with calibration, uncertainty and skin-tone analysis provides a template for assessing the readiness of AI-assisted dermatology systems. The error-detection AUC of 0.777 suggests that a threshold on predictive entropy could be used to route uncertain cases to specialist review, reducing the risk of automated misdiagnosis.

2. **For dataset design:** The near-random performance on PAD-UFES-20 when held out demonstrates that training on dermoscopic images alone is insufficient for clinical deployment in settings where clinical photographs are the primary imaging modality. Future multi-site skin cancer datasets should ensure balanced representation of both imaging modalities.

3. **For fairness monitoring:** DermFusion-DG's smallest skin-tone gap (ΔF1 = +0.109 vs +0.283 for Image Only) provides preliminary evidence that multimodal fusion may partially mitigate skin-tone bias, but the limited sample sizes and absence of Fitzpatrick types V–VI demonstrate that current benchmark datasets are insufficient for comprehensive fairness assessment.


## 5.10 Research Limitations

The following limitations bound the interpretation and generalisability of the experimental results:

1. **Reduced model capacity.** The Kaggle runner uses ConvNeXt-Tiny (approximately 28 million parameters) rather than the PanDerm ViT-Large backbone (approximately 307 million parameters) described in Chapter 3. The smaller encoder may limit the model's ability to extract fine-grained dermoscopic features. The text encoder (PubMedBERT) is omitted entirely because no structured clinical text is available in the Kaggle-hosted collections.

2. **Four domains instead of five.** MILK10k was not available on the Kaggle platform, reducing the number of source domains from five to four and potentially limiting the diversity of training data. All four included domains are from the ISIC archive or PAD-UFES-20.

3. **No locked external test datasets.** The three external test collections (MIDAS, SLICE-3D and DDI) were unavailable for direct evaluation. The leave-one-dataset-out protocol serves as a proxy for cross-dataset generalisation, but it does not replace evaluation on truly external, prospectively collected datasets.

4. **Limited statistical power.** Only two random seeds were used for Protocol P1 runs, providing limited estimates of variance. Confidence intervals for some metrics may be wide, and the significance tests are conducted on paired predictions from a single seed rather than across multiple independent training runs.

5. **Imbalanced modality availability.** Three of four source domains contain only dermoscopic images, and only PAD-UFES-20 provides clinical photographs. This severe modality imbalance limits the model's ability to learn effective cross-modal attention and may explain the negative P1 result relative to simpler baselines.

6. **No per-component DG ablation.** The Kaggle runner compares the full DG suite against no DG losses. Individual ablation of MixStyle, adversarial training, CORAL and SupCon was not performed, so the contribution of each component cannot be isolated.

7. **Skin-tone analysis limited to Fitzpatrick I–IV.** The P1 test set contains insufficient samples of Fitzpatrick types V and VI for meaningful subgroup analysis. The fairness assessment therefore does not cover the full range of skin tones, which is a critical gap for equitable clinical deployment.

8. **GPU memory constraints.** The Tesla T4 (15.6 GB) limited the batch size to 48, the image resolution to 224 × 224, and precluded the use of the PanDerm ViT-Large backbone. These constraints may have affected training dynamics and final performance.

9. **Single evaluation fold.** Protocol P1 uses only fold 0 as the test set rather than full five-fold cross-validation. While the patient-grouped split prevents leakage, the single fold means that results depend on the specific partition and may not generalise to other folds.


## 5.11 Recommendations for Future Work

Based on the findings and limitations of this research, the following directions are recommended for future investigation:

1. **Full-scale implementation with PanDerm ViT-Large.** The proposed DermFusion-DG architecture should be evaluated with the full PanDerm ViT-Large backbone on higher-resolution inputs (384 × 384 or 448 × 448) using multi-GPU training. This would test whether the negative P1 result is an artefact of the reduced encoder capacity or a fundamental limitation of the cross-modal fusion approach under single-modality-dominant data.

2. **Inclusion of MILK10k and external test datasets.** MILK10k should be obtained through direct access to the ISIC archive API, and the locked external test collections (MIDAS, SLICE-3D, DDI) should be accessed through their respective data-sharing agreements. Evaluation on these genuinely external datasets would provide stronger evidence of cross-dataset generalisation.

3. **Text modality integration.** Clinical text from dermatology reports or structured findings should be integrated via the PubMedBERT text encoder. This would test whether the fourth modality provides complementary information and whether the cross-modal transformer can effectively learn cross-modal relationships with a richer multimodal signal.

4. **Per-component DG ablation.** Individual removal of MixStyle, adversarial training, CORAL alignment and supervised contrastive loss would identify which components contribute most to the cross-domain benefit. This is particularly relevant because the full DG suite slightly hurts within-distribution performance, and a more parsimonious subset might achieve better trade-offs.

5. **Cross-modality domain adaptation.** The near-random performance on PAD-UFES-20 when held out indicates that specific cross-modality transfer methods (such as CycleGAN-based style transfer between dermoscopy and clinical photography, or modality-specific normalisation) are needed beyond the current DG framework.

6. **Extended fairness evaluation.** The skin-tone subgroup analysis should be extended to include Fitzpatrick types V and VI, using datasets such as DDI that are specifically designed for diverse skin-tone representation. Intersectional analysis (skin tone × age × sex) would provide a more comprehensive fairness assessment.

7. **Multiple random seeds and full cross-validation.** Future experiments should use at least five random seeds for P1 and report all five cross-validation folds to strengthen statistical claims and reduce the risk of partition-dependent results.

8. **Clinical validation study.** The error-detection AUC of 0.777 suggests that uncertainty-based flagging could be useful in clinical practice. A prospective study comparing AI-assisted diagnosis (with uncertainty flagging) against unaided diagnosis would provide evidence of clinical utility.

9. **Modality dropout rate optimisation.** The modality dropout rate (p = 0.3) was set based on common practice rather than optimised for the specific modality availability distribution of the dataset. A sweep over dropout rates, potentially with per-modality rates reflecting the actual missing rates, may improve performance.


## 5.12 Final Conclusion

This thesis proposed, implemented and experimentally evaluated DermFusion-DG, a missing-modality-aware multimodal fusion and domain-generalisation framework for robust eight-class skin cancer classification. The framework addresses two fundamental challenges in automated dermatological diagnosis: the frequent absence of one or more input modalities in routine clinical practice, and the performance degradation that occurs when a model trained on one dataset is applied to data from a different clinical site or imaging device.

The experimental evaluation, based on 23 genuine training runs executed on Kaggle across six model variants, four source domains and 27,629 lesion-level records, provides an honest assessment of the framework's strengths and limitations. DermFusion-DG's primary strengths lie not in within-distribution classification accuracy — where simpler baselines perform comparably or better — but in three dimensions that are critical for clinical deployment: (i) the missing-modality-aware mechanisms provide a statistically significant improvement over naive imputation and substantially reduce training variance; (ii) the domain-generalisation mechanisms improve cross-dataset performance within dermoscopy, with a clinically meaningful improvement of +0.108 when HAM10000 is held out; and (iii) the model exhibits the smallest skin-tone performance disparity among all variants and provides moderately well-calibrated, uncertainty-informative predictions suitable for decision-support applications.

The research makes four contributions to the field: a missing-modality-aware multimodal fusion architecture with explicit absence representation, the application of combined domain-generalisation losses to a cross-modal transformer representation, a comprehensive leakage-controlled and fairness-aware evaluation protocol, and empirical evidence of the interaction between missing-modality handling and domain generalisation. These contributions are validated within the scope of the Kaggle runner experiments and would benefit from further evaluation with the full PanDerm ViT-Large backbone, additional source domains and locked external test datasets.

The honest reporting of negative results — particularly the finding that DermFusion-DG does not outperform simpler baselines under within-distribution evaluation — is itself a contribution to the field. It highlights the importance of matching multimodal architectures to the actual modality availability of training data, provides a cautionary example against assuming that more complex architectures are universally superior, and demonstrates that the value of missing-modality awareness and domain generalisation may be realised primarily under deployment conditions that differ from the training distribution — precisely the conditions under which clinical AI systems must operate.
