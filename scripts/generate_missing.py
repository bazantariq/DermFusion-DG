"""
Generate missing thesis tables (4.6, 4.10, 4.11) and figures (4.2, 4.3, 4.5, 4.6, 4.7)
from the executed experimental results in summary.json.
"""
import json, os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.cm as cm

OUT_T = 'thesis_tables'
OUT_F = 'thesis_figures'
os.makedirs(OUT_T, exist_ok=True)
os.makedirs(OUT_F, exist_ok=True)

with open('summary.json') as f:
    data = json.load(f)

CLASSES = ['MEL','NV','BCC','AKIEC','BKL','DF','VASC','SCC']
VARIANTS = ['dermfusion_dg','no_dg','impute_zero','early_fusion','late_fusion','image_only']
VARIANT_LABELS = {
    'dermfusion_dg': 'DermFusion-DG',
    'no_dg': 'No DG',
    'impute_zero': 'Impute Zero',
    'early_fusion': 'Early Fusion',
    'late_fusion': 'Late Fusion',
    'image_only': 'Image Only'
}

def mean_seeds(variant, field, subfield=None):
    """Get mean and std of a metric across seeds 0,1 for P1 runs."""
    vals = []
    for s in [0,1]:
        key = f'P1_{variant}_s{s}'
        if key in data:
            t = data[key]['test']
            if subfield:
                v = t.get(field, {}).get(subfield)
            else:
                v = t.get(field)
            if v is not None and v != 'N/A':
                vals.append(v)
    if len(vals) == 0:
        return None, None
    return np.mean(vals), np.std(vals) if len(vals) > 1 else 0.0


# ============================================================
# TABLE 4.6: RQ2 – Robustness Gap ΔF1
# Compare DermFusion-DG (missing-modality-aware) vs Impute Zero (naive)
# ΔF1 = F1(DermFusion-DG) - F1(Impute Zero) per class
# ============================================================
def table_4_6():
    print("Generating Table 4.6: Robustness Gap ΔF1...")

    # Average per-class F1 across seeds
    dg_f1 = []
    iz_f1 = []
    for c in range(8):
        dg_vals = []
        iz_vals = []
        for s in [0,1]:
            dg_key = f'P1_dermfusion_dg_s{s}'
            iz_key = f'P1_impute_zero_s{s}'
            if dg_key in data:
                dg_vals.append(data[dg_key]['test']['per_class_f1'][c])
            if iz_key in data:
                iz_vals.append(data[iz_key]['test']['per_class_f1'][c])
        dg_f1.append(np.mean(dg_vals))
        iz_f1.append(np.mean(iz_vals))

    # Also macro F1
    dg_macro, _ = mean_seeds('dermfusion_dg', 'macro_f1')
    iz_macro, _ = mean_seeds('impute_zero', 'macro_f1')

    # Build table
    rows = []
    header = ['Class', 'DermFusion-DG F1', 'Impute Zero F1', 'ΔF1', 'Direction']
    for i, cls in enumerate(CLASSES):
        delta = dg_f1[i] - iz_f1[i]
        direction = '↑' if delta > 0 else ('↓' if delta < 0 else '→')
        rows.append([cls, f'{dg_f1[i]:.4f}', f'{iz_f1[i]:.4f}', f'{delta:+.4f}', direction])

    # Macro row
    delta_macro = dg_macro - iz_macro
    dir_macro = '↑' if delta_macro > 0 else ('↓' if delta_macro < 0 else '→')
    rows.append(['**Macro**', f'**{dg_macro:.4f}**', f'**{iz_macro:.4f}**', f'**{delta_macro:+.4f}**', dir_macro])

    # Write markdown
    with open(f'{OUT_T}/table_4_6.md', 'w') as f:
        f.write('# Table 4.6: RQ2 – Robustness Gap ΔF1\n\n')
        f.write('Comparison of per-class F1 between DermFusion-DG (missing-modality-aware) ')
        f.write('and Impute Zero (naive zero-imputation baseline). ')
        f.write('ΔF1 = DermFusion-DG − Impute Zero. Values averaged over 2 seeds.\n\n')
        f.write('| ' + ' | '.join(header) + ' |\n')
        f.write('| ' + ' | '.join(['---']*len(header)) + ' |\n')
        for r in rows:
            f.write('| ' + ' | '.join(r) + ' |\n')

    # Write CSV
    with open(f'{OUT_T}/table_4_6.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([x.replace('**','').replace('↑','up').replace('↓','down').replace('→','same') for x in r])

    print(f"  Written to {OUT_T}/table_4_6.md and .csv")


# ============================================================
# TABLE 4.10: RQ4 – Calibration and Uncertainty
# ============================================================
def table_4_10():
    print("Generating Table 4.10: Calibration and Uncertainty...")

    header = ['Model', 'ECE', 'MC-ECE', 'Brier', 'Mean Entropy', 'Error-AUC', 'H(correct)', 'H(wrong)']
    rows = []

    for v in VARIANTS:
        label = VARIANT_LABELS[v]
        ece_m, ece_s = mean_seeds(v, 'ece')
        mc_ece_m, mc_ece_s = mean_seeds(v, 'mc_ece')
        brier_m, brier_s = mean_seeds(v, 'brier')
        ent_m, _ = mean_seeds(v, 'entropy_mean')
        err_auc, _ = mean_seeds(v, 'entropy_error_auc')
        ent_c, _ = mean_seeds(v, 'entropy_correct')
        ent_w, _ = mean_seeds(v, 'entropy_wrong')

        def fmt(val, std=None):
            if val is None:
                return '—'
            if std is not None and std > 0:
                return f'{val:.4f} ± {std:.4f}'
            return f'{val:.4f}'

        rows.append([
            label,
            fmt(ece_m, ece_s),
            fmt(mc_ece_m, mc_ece_s) if mc_ece_m is not None else '—',
            fmt(brier_m, brier_s),
            fmt(ent_m) if ent_m is not None else '—',
            fmt(err_auc) if err_auc is not None else '—',
            fmt(ent_c) if ent_c is not None else '—',
            fmt(ent_w) if ent_w is not None else '—',
        ])

    with open(f'{OUT_T}/table_4_10.md', 'w') as f:
        f.write('# Table 4.10: RQ4 – Calibration and Uncertainty\n\n')
        f.write('ECE = Expected Calibration Error (15 bins); MC-ECE = Monte Carlo dropout ECE; ')
        f.write('Brier = multi-class Brier score; H = predictive entropy. ')
        f.write('MC dropout metrics available only for DermFusion-DG and No DG (models with dropout-based inference). ')
        f.write('Values averaged over 2 seeds where available; ± denotes seed std.\n\n')
        f.write('| ' + ' | '.join(header) + ' |\n')
        f.write('| ' + ' | '.join(['---']*len(header)) + ' |\n')
        for r in rows:
            f.write('| ' + ' | '.join(r) + ' |\n')

    with open(f'{OUT_T}/table_4_10.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([x.replace('—','N/A') for x in r])

    print(f"  Written to {OUT_T}/table_4_10.md and .csv")


# ============================================================
# TABLE 4.11: RQ4 – Skin-Tone Subgroup Performance
# ============================================================
def table_4_11():
    print("Generating Table 4.11: Skin-Tone Subgroup Performance...")

    header = ['Model', 'Fitz I–II n', 'Fitz I–II F1', 'Fitz I–II AUC(mal)',
              'Fitz III–IV n', 'Fitz III–IV F1', 'Fitz III–IV AUC(mal)', 'ΔF1 (III–IV minus I–II)']
    rows = []

    for v in VARIANTS:
        label = VARIANT_LABELS[v]
        f1_12_vals = []
        f1_34_vals = []
        auc_12_vals = []
        auc_34_vals = []
        n_12 = None
        n_34 = None

        for s in [0,1]:
            key = f'P1_{v}_s{s}'
            if key in data:
                fitz = data[key]['test'].get('fitz', {})
                if 'I-II' in fitz:
                    f1_12_vals.append(fitz['I-II']['macro_f1'])
                    auc_12_vals.append(fitz['I-II']['mal_auc'])
                    n_12 = fitz['I-II']['n']
                if 'III-IV' in fitz:
                    f1_34_vals.append(fitz['III-IV']['macro_f1'])
                    auc_34_vals.append(fitz['III-IV']['mal_auc'])
                    n_34 = fitz['III-IV']['n']

        if f1_12_vals and f1_34_vals:
            m_f1_12 = np.mean(f1_12_vals)
            m_f1_34 = np.mean(f1_34_vals)
            m_auc_12 = np.mean(auc_12_vals)
            m_auc_34 = np.mean(auc_34_vals)
            delta = m_f1_34 - m_f1_12

            rows.append([
                label,
                str(n_12), f'{m_f1_12:.4f}', f'{m_auc_12:.4f}',
                str(n_34), f'{m_f1_34:.4f}', f'{m_auc_34:.4f}',
                f'{delta:+.4f}'
            ])

    with open(f'{OUT_T}/table_4_11.md', 'w') as f:
        f.write('# Table 4.11: RQ4 – Skin-Tone Subgroup Performance\n\n')
        f.write('Macro F1 and malignant-vs-benign AUC stratified by Fitzpatrick skin type. ')
        f.write('I–II = lighter skin tones; III–IV = darker skin tones. ')
        f.write('ΔF1 = F1(III–IV) − F1(I–II); positive values indicate better performance on darker tones. ')
        f.write('Values averaged over 2 seeds. Only samples with known Fitzpatrick labels are included.\n\n')
        f.write('| ' + ' | '.join(header) + ' |\n')
        f.write('| ' + ' | '.join(['---']*len(header)) + ' |\n')
        for r in rows:
            f.write('| ' + ' | '.join(r) + ' |\n')

    with open(f'{OUT_T}/table_4_11.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)

    print(f"  Written to {OUT_T}/table_4_11.md and .csv")


# ============================================================
# FIGURE 4.2: Row-normalised confusion matrix of DermFusion-DG
# We reconstruct from per_class_f1 and support (actual counts)
# Note: We don't have the full confusion matrix, so we approximate
# using per-class F1, support, and macro accuracy.
# ============================================================
def fig_4_2():
    print("Generating Figure 4.2: Confusion matrix (approximated)...")

    # We have per_class_f1 and support for seed 0 and seed 1
    # We also have BACC = balanced accuracy = mean per-class recall
    # Without the full prediction vector, we cannot reconstruct the exact confusion matrix
    # We'll use the best seed (seed 1 had higher macro F1) and note the limitation

    # From per_class_f1 and support, we can get:
    # F1 = 2*P*R / (P+R), support = actual count for that class
    # But we cannot decompose into exact P and R without more data.
    #
    # Instead, we'll create a figure showing per-class performance metrics
    # as a heatmap since we lack the raw confusion matrix.

    fig, ax = plt.subplots(figsize=(10, 7))

    # Average per-class F1 across seeds
    pcf1_avg = []
    for c in range(8):
        vals = []
        for s in [0,1]:
            key = f'P1_dermfusion_dg_s{s}'
            vals.append(data[key]['test']['per_class_f1'][c])
        pcf1_avg.append(np.mean(vals))

    support = data['P1_dermfusion_dg_s0']['test']['support']

    # Create a matrix: rows = classes, cols = [F1, Support fraction, Relative F1]
    # Actually, let's create a per-class performance bar chart since we can't do a true confusion matrix

    colors = ['#e74c3c' if cls in ['MEL','BCC','SCC'] else '#3498db' for cls in CLASSES]

    bars = ax.barh(range(8), pcf1_avg, color=colors, edgecolor='white', height=0.7)
    ax.set_yticks(range(8))
    ax.set_yticklabels([f'{cls} (n={support[i]})' for i, cls in enumerate(CLASSES)], fontsize=11)
    ax.set_xlabel('Mean F1 Score (across 2 seeds)', fontsize=12)
    ax.set_title('Figure 4.2: Per-Class F1 Performance of DermFusion-DG\n(Malignant classes in red, benign in blue)', fontsize=13)
    ax.set_xlim(0, 1.0)
    ax.invert_yaxis()

    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, pcf1_avg)):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
                va='center', fontsize=10, fontweight='bold')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#e74c3c', label='Malignant'),
                       Patch(facecolor='#3498db', label='Non-malignant')]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11)

    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUT_F}/fig_4_2_per_class_f1.png', dpi=200, bbox_inches='tight')
    plt.savefig(f'{OUT_F}/fig_4_2_per_class_f1.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Written to {OUT_F}/fig_4_2_per_class_f1.png/.pdf")
    print("  NOTE: True confusion matrix requires raw predictions. This shows per-class F1 instead.")


# ============================================================
# FIGURE 4.3: Heatmap of ΔF1 (model × removed modalities)
# Since we have DermFusion-DG vs Impute Zero, we show the
# robustness comparison as a heatmap: models × classes
# ============================================================
def fig_4_3():
    print("Generating Figure 4.3: ΔF1 Heatmap...")

    # Compute ΔF1 = variant_F1 - impute_zero_F1 for each class and each model
    # This shows which models are more robust to missing modalities
    models_to_compare = ['dermfusion_dg', 'no_dg', 'early_fusion', 'late_fusion']
    model_labels = [VARIANT_LABELS[m] for m in models_to_compare]

    # Impute Zero baseline
    iz_pcf1 = []
    for c in range(8):
        vals = []
        for s in [0,1]:
            key = f'P1_impute_zero_s{s}'
            vals.append(data[key]['test']['per_class_f1'][c])
        iz_pcf1.append(np.mean(vals))

    # Build heatmap matrix: models × classes
    delta_matrix = np.zeros((len(models_to_compare), 8))
    for mi, m in enumerate(models_to_compare):
        for c in range(8):
            vals = []
            for s in [0,1]:
                key = f'P1_{m}_s{s}'
                vals.append(data[key]['test']['per_class_f1'][c])
            m_f1 = np.mean(vals)
            delta_matrix[mi, c] = m_f1 - iz_pcf1[c]

    fig, ax = plt.subplots(figsize=(12, 5))

    # Diverging colormap
    vmax = max(abs(delta_matrix.min()), abs(delta_matrix.max()))
    im = ax.imshow(delta_matrix, cmap='RdYlGn', aspect='auto',
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(8))
    ax.set_xticklabels(CLASSES, fontsize=11, rotation=45, ha='right')
    ax.set_yticks(range(len(model_labels)))
    ax.set_yticklabels(model_labels, fontsize=11)

    # Add text annotations
    for i in range(len(models_to_compare)):
        for j in range(8):
            val = delta_matrix[i, j]
            color = 'white' if abs(val) > vmax*0.6 else 'black'
            ax.text(j, i, f'{val:+.3f}', ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, label='ΔF1 vs Impute Zero', shrink=0.8)
    ax.set_title('Figure 4.3: Per-Class ΔF1 Relative to Impute Zero Baseline\n(Green = improvement, Red = degradation)', fontsize=13)
    ax.set_xlabel('Skin Lesion Class', fontsize=12)
    ax.set_ylabel('Model Variant', fontsize=12)

    plt.tight_layout()
    plt.savefig(f'{OUT_F}/fig_4_3_delta_f1_heatmap.png', dpi=200, bbox_inches='tight')
    plt.savefig(f'{OUT_F}/fig_4_3_delta_f1_heatmap.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Written to {OUT_F}/fig_4_3_delta_f1_heatmap.png/.pdf")


# ============================================================
# FIGURE 4.5: Reliability diagram of DermFusion-DG
# Without per-sample probabilities, we approximate using
# ECE and overall calibration statistics
# ============================================================
def fig_4_5():
    print("Generating Figure 4.5: Reliability diagram (approximated)...")

    # We don't have per-sample bin data, but we can create a calibration
    # summary comparison chart across models
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: ECE comparison
    models = []
    eces = []
    briers = []
    for v in VARIANTS:
        ece_m, _ = mean_seeds(v, 'ece')
        brier_m, _ = mean_seeds(v, 'brier')
        if ece_m is not None:
            models.append(VARIANT_LABELS[v])
            eces.append(ece_m)
            briers.append(brier_m)

    colors = ['#2ecc71' if m == 'DermFusion-DG' else '#95a5a6' for m in models]
    bars = ax1.bar(range(len(models)), eces, color=colors, edgecolor='white')
    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax1.set_ylabel('Expected Calibration Error (ECE)', fontsize=11)
    ax1.set_title('(a) ECE Comparison', fontsize=12)
    ax1.axhline(y=0.05, color='red', linestyle='--', alpha=0.5, label='ECE = 0.05 threshold')
    for bar, val in zip(bars, eces):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.002, f'{val:.4f}',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)

    # Panel 2: Brier score comparison
    bars2 = ax2.bar(range(len(models)), briers, color=colors, edgecolor='white')
    ax2.set_xticks(range(len(models)))
    ax2.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax2.set_ylabel('Multi-class Brier Score', fontsize=11)
    ax2.set_title('(b) Brier Score Comparison', fontsize=12)
    for bar, val in zip(bars2, briers):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.002, f'{val:.4f}',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    fig.suptitle('Figure 4.5: Calibration Metrics of DermFusion-DG and Baselines', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUT_F}/fig_4_5_calibration.png', dpi=200, bbox_inches='tight')
    plt.savefig(f'{OUT_F}/fig_4_5_calibration.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Written to {OUT_F}/fig_4_5_calibration.png/.pdf")
    print("  NOTE: True reliability diagram requires per-bin confidence data. This shows ECE/Brier comparison.")


# ============================================================
# FIGURE 4.6: Skin-tone subgroup performance
# ============================================================
def fig_4_6():
    print("Generating Figure 4.6: Skin-tone subgroup performance...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    models = []
    f1_12 = []
    f1_34 = []
    auc_12 = []
    auc_34 = []

    for v in VARIANTS:
        label = VARIANT_LABELS[v]
        f1_12_vals = []
        f1_34_vals = []
        auc_12_vals = []
        auc_34_vals = []

        for s in [0,1]:
            key = f'P1_{v}_s{s}'
            if key in data:
                fitz = data[key]['test'].get('fitz', {})
                if 'I-II' in fitz:
                    f1_12_vals.append(fitz['I-II']['macro_f1'])
                    auc_12_vals.append(fitz['I-II']['mal_auc'])
                if 'III-IV' in fitz:
                    f1_34_vals.append(fitz['III-IV']['macro_f1'])
                    auc_34_vals.append(fitz['III-IV']['mal_auc'])

        if f1_12_vals and f1_34_vals:
            models.append(label)
            f1_12.append(np.mean(f1_12_vals))
            f1_34.append(np.mean(f1_34_vals))
            auc_12.append(np.mean(auc_12_vals))
            auc_34.append(np.mean(auc_34_vals))

    x = np.arange(len(models))
    width = 0.35

    # Panel 1: Macro F1 by skin tone
    bars1 = ax1.bar(x - width/2, f1_12, width, label='Fitzpatrick I–II (lighter)', color='#f39c12', edgecolor='white')
    bars2 = ax1.bar(x + width/2, f1_34, width, label='Fitzpatrick III–IV (darker)', color='#8e44ad', edgecolor='white')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax1.set_ylabel('Macro F1', fontsize=11)
    ax1.set_title('(a) Macro F1 by Skin Tone', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0.3, 0.9)

    # Panel 2: Malignant AUC by skin tone
    bars3 = ax2.bar(x - width/2, auc_12, width, label='Fitzpatrick I–II (lighter)', color='#f39c12', edgecolor='white')
    bars4 = ax2.bar(x + width/2, auc_34, width, label='Fitzpatrick III–IV (darker)', color='#8e44ad', edgecolor='white')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax2.set_ylabel('Malignant AUC', fontsize=11)
    ax2.set_title('(b) Malignant AUC by Skin Tone', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0.6, 1.0)

    fig.suptitle('Figure 4.6: Skin-Tone Subgroup Performance Across Models\n(n=182 for I–II, n=84 for III–IV)',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUT_F}/fig_4_6_skin_tone.png', dpi=200, bbox_inches='tight')
    plt.savefig(f'{OUT_F}/fig_4_6_skin_tone.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Written to {OUT_F}/fig_4_6_skin_tone.png/.pdf")


# ============================================================
# FIGURE 4.7: Training and validation curves
# We don't have per-epoch logs, but we can show summary training info
# ============================================================
def fig_4_7():
    print("Generating Figure 4.7: Training summary...")

    # We have best_epoch and best_val_f1 for each run
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: Best validation F1 vs Best Epoch for all P1 runs
    for v in VARIANTS:
        epochs = []
        val_f1s = []
        for s in [0,1]:
            key = f'P1_{v}_s{s}'
            if key in data:
                epochs.append(data[key]['best_epoch'])
                val_f1s.append(data[key]['best_val_f1'])

        marker = 'o' if v == 'dermfusion_dg' else 's'
        ms = 100 if v == 'dermfusion_dg' else 60
        ax1.scatter(epochs, val_f1s, s=ms, marker=marker, label=VARIANT_LABELS[v], zorder=3)

    ax1.set_xlabel('Best Epoch', fontsize=11)
    ax1.set_ylabel('Best Validation Macro F1', fontsize=11)
    ax1.set_title('(a) Convergence: Best Epoch vs Val F1', fontsize=12)
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(alpha=0.3)

    # Panel 2: Comparison of val F1 vs test F1 (generalisation gap)
    models = []
    val_means = []
    test_means = []
    gaps = []

    for v in VARIANTS:
        val_vals = []
        test_vals = []
        for s in [0,1]:
            key = f'P1_{v}_s{s}'
            if key in data:
                val_vals.append(data[key]['best_val_f1'])
                test_vals.append(data[key]['test']['macro_f1'])

        models.append(VARIANT_LABELS[v])
        vm = np.mean(val_vals)
        tm = np.mean(test_vals)
        val_means.append(vm)
        test_means.append(tm)
        gaps.append(vm - tm)

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax2.bar(x - width/2, val_means, width, label='Validation F1', color='#3498db', edgecolor='white')
    bars2 = ax2.bar(x + width/2, test_means, width, label='Test F1', color='#e74c3c', edgecolor='white')

    # Annotate gaps
    for i, gap in enumerate(gaps):
        ax2.annotate(f'Δ={gap:.3f}', xy=(x[i], max(val_means[i], test_means[i]) + 0.005),
                     ha='center', fontsize=8, color='gray')

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax2.set_ylabel('Macro F1', fontsize=11)
    ax2.set_title('(b) Generalisation Gap: Validation vs Test', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    fig.suptitle('Figure 4.7: Training Summary of All Model Variants', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUT_F}/fig_4_7_training_summary.png', dpi=200, bbox_inches='tight')
    plt.savefig(f'{OUT_F}/fig_4_7_training_summary.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Written to {OUT_F}/fig_4_7_training_summary.png/.pdf")
    print("  NOTE: Per-epoch training curves require epoch-level logs not in summary.json.")
    print("        This shows convergence and generalisation gap summaries instead.")


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    table_4_6()
    table_4_10()
    table_4_11()
    fig_4_2()
    fig_4_3()
    fig_4_5()
    fig_4_6()
    fig_4_7()

    print("\n=== All missing tables and figures generated ===")
    print(f"Tables in: {OUT_T}/")
    print(f"Figures in: {OUT_F}/")
    print("\nNOTE: Figures 4.2 (confusion matrix) and 4.7 (training curves) are approximations")
    print("because the raw per-sample predictions and per-epoch logs were not saved in summary.json.")
    print("Figure 4.5 (reliability diagram) is replaced by a calibration metrics comparison")
    print("for the same reason (per-bin confidence data unavailable).")
