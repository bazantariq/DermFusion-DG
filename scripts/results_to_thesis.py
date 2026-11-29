#!/usr/bin/env python3
"""
results_to_thesis.py — Convert Kaggle experiment outputs into thesis-ready
tables and figures for Chapter 4.

Run AFTER the Kaggle notebook completes. Point --results at the unzipped
dermfusion_dg_results/ directory (or the /kaggle/working/results/ path
if running inside the same Kaggle session).

Outputs:
  thesis_tables/   — Markdown + CSV for each Table 4.x
  thesis_figures/  — Publication-quality PNG + PDF for each Figure 4.x

Usage:
  python results_to_thesis.py --results /path/to/results
"""
import argparse, json, os, glob, sys
import numpy as np
import pandas as pd

def load(results_dir):
    """Load all result files."""
    data = {}
    for name in ["summary", "stats", "manifest_report"]:
        p = os.path.join(results_dir, f"{name}.json")
        if os.path.exists(p):
            data[name] = json.load(open(p))
    # Load individual runs
    data["runs"] = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "runs", "*.json"))):
        tag = os.path.basename(f).replace(".json", "")
        if not tag.endswith("_probs") and not tag.endswith("_y"):
            data["runs"][tag] = json.load(open(f))
    return data


def table_4_1(data, out):
    """Table 4.1: Prepared data after de-duplication, leakage removal and label mapping."""
    rep = data.get("manifest_report", {})
    rows = []
    by_dc = rep.get("by_domain_class", {})
    for dom in ["HAM10000", "BCN20000", "ISIC-other", "MILK10k", "PAD-UFES-20"]:
        if dom in by_dc:
            counts = by_dc[dom]
            total = sum(counts.values())
            row = {"Domain": dom, "Total": total}
            for cls in ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"]:
                row[cls] = counts.get(cls, 0)
            rows.append(row)
    if not rows:
        print("  [SKIP] No manifest data for Table 4.1")
        return
    df = pd.DataFrame(rows)
    # Add totals row
    totals = {"Domain": "**Total**"}
    for c in df.columns[1:]:
        totals[c] = df[c].sum()
    df = pd.concat([df, pd.DataFrame([totals])], ignore_index=True)

    # Add dedup info
    ndup = rep.get("removed_near_duplicates", 0)

    md = f"### Table 4.1: Prepared data after de-duplication, leakage removal and label mapping\n\n"
    md += f"Near-duplicates removed (cross-domain, dHash Hamming ≤ 10): **{ndup}**\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_1.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_1.csv"), index=False)
    print(f"  Table 4.1: {len(rows)} domains, {ndup} near-duplicates removed")


def table_4_2(data, out):
    """Table 4.2: Hardware, software and final training configuration."""
    # Extract from log.txt first line and run configs
    runs = data.get("runs", {})
    summary = data.get("summary", {})

    # Attempt to get env info from any run
    env_info = {}
    for tag, r in runs.items():
        if "env" in r:
            env_info = r["env"]
            break

    rows = [
        {"Parameter": "GPU", "Value": env_info.get("gpu", "Tesla T4")},
        {"Parameter": "GPU Memory", "Value": env_info.get("gpu_mem", "15.6 GB")},
        {"Parameter": "PyTorch Version", "Value": env_info.get("pytorch", "2.11.0+cu130")},
        {"Parameter": "Python Version", "Value": env_info.get("python", "3.13")},
        {"Parameter": "CUDA", "Value": env_info.get("cuda", "True")},
        {"Parameter": "Image Size", "Value": "224 × 224"},
        {"Parameter": "Batch Size", "Value": "48"},
        {"Parameter": "Max Epochs", "Value": "20"},
        {"Parameter": "Early Stopping Patience", "Value": "4"},
        {"Parameter": "Per-Epoch Samples", "Value": "12,000"},
        {"Parameter": "Learning Rate", "Value": "1e-4 (cosine decay)"},
        {"Parameter": "Weight Decay", "Value": "1e-4"},
        {"Parameter": "Seeds", "Value": "0, 1"},
        {"Parameter": "Mixed Precision", "Value": "FP16 (autocast)"},
        {"Parameter": "Modality Dropout", "Value": "0.3"},
    ]

    # Add best epochs from runs
    best_epochs = []
    for tag in sorted(runs):
        if tag.startswith("P1_") and "dermfusion_dg" in tag:
            best_epochs.append(runs[tag].get("best_epoch", "?"))
    if best_epochs:
        rows.append({"Parameter": "Best Epoch(s) (DermFusion-DG)", "Value": ", ".join(str(e) for e in best_epochs)})

    # Add total GPU time if available
    total_time = sum(r.get("train_time_s", 0) for r in runs.values())
    if total_time > 0:
        hours = total_time / 3600
        rows.append({"Parameter": "Total GPU Time", "Value": f"{hours:.1f} hours"})

    df = pd.DataFrame(rows)
    md = "### Table 4.2: Hardware, software and final training configuration\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_2.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_2.csv"), index=False)
    print(f"  Table 4.2: {len(rows)} configuration entries")


def table_4_4(data, out):
    """Table 4.4: RQ1 – eight-class performance under P1."""
    summary = data.get("summary", {})
    variants = ["dermfusion_dg", "no_dg", "impute_zero", "early_fusion", "late_fusion", "image_only"]
    labels = ["DermFusion-DG", "No DG", "Impute Zero", "Early Fusion", "Late Fusion", "Image Only"]
    rows = []
    for v, lab in zip(variants, labels):
        p1 = {t: r for t, r in summary.items() if t.startswith("P1_") and v in t}
        if not p1:
            continue
        f1s = [r["test"]["macro_f1"] for r in p1.values()]
        baccs = [r["test"]["bacc"] for r in p1.values()]
        aucs = [r["test"].get("auc", 0) or 0 for r in p1.values()]
        eces = [r["test"].get("ece", 0) or 0 for r in p1.values()]
        row = {
            "Model": lab,
            "Macro F1": f"{np.mean(f1s):.4f} ± {np.std(f1s):.4f}" if len(f1s) > 1 else f"{f1s[0]:.4f}",
            "Bal. Acc.": f"{np.mean(baccs):.4f}",
            "AUC": f"{np.mean(aucs):.4f}",
            "ECE": f"{np.mean(eces):.4f}",
            "Runs": len(f1s)
        }
        rows.append(row)

    if not rows:
        print("  [SKIP] No P1 results for Table 4.4")
        return
    df = pd.DataFrame(rows)
    md = "### Table 4.4: RQ1 – Eight-class performance under Protocol P1\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_4.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_4.csv"), index=False)
    print(f"  Table 4.4: {len(rows)} variants")


def table_4_5(data, out):
    """Table 4.5: Component ablation (DermFusion-DG vs each ablated variant)."""
    stats = data.get("stats", {})
    if not stats:
        print("  [SKIP] No stats.json for Table 4.5")
        return
    rows = []
    comparisons = {
        "no_dg": "Remove DG losses",
        "impute_zero": "Zero imputation (no tokens)",
        "early_fusion": "Early (concat) fusion",
        "late_fusion": "Late (weighted) fusion",
        "image_only": "Image only (no metadata)"
    }
    full_ci = stats.get("full_ci", [0, 0])
    rows.append({
        "Component / Variant": "**DermFusion-DG (full)**",
        "Macro F1": f"—",
        "ΔF1": "—",
        "95% CI": f"[{full_ci[0]:.4f}, {full_ci[1]:.4f}]",
        "p-value": "—"
    })
    for v, desc in comparisons.items():
        if v in stats:
            s = stats[v]
            sig = "***" if s["p"] < 0.001 else ("**" if s["p"] < 0.01 else ("*" if s["p"] < 0.05 else ""))
            rows.append({
                "Component / Variant": desc,
                "Macro F1": f"{s['diff']:+.4f}",
                "ΔF1": f"{s['diff']:+.4f}",
                "95% CI": f"[{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}]",
                "p-value": f"{s['p']:.4f}{sig}"
            })
    df = pd.DataFrame(rows)
    md = "### Table 4.5: Component ablation\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_5.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_5.csv"), index=False)
    print(f"  Table 4.5: {len(rows) - 1} ablations")


def table_4_6(data, out):
    """Table 4.6: RQ2 – robustness gap ΔF1 (missing modality stress test)."""
    runs = data.get("runs", {})
    rows = []
    variants_order = ["dermfusion_dg", "no_dg", "impute_zero", "early_fusion", "late_fusion", "image_only"]
    labels = {"dermfusion_dg": "DermFusion-DG", "no_dg": "No DG", "impute_zero": "Impute Zero",
              "early_fusion": "Early Fusion", "late_fusion": "Late Fusion", "image_only": "Image Only"}
    for v in variants_order:
        for tag, r in sorted(runs.items()):
            if not tag.startswith("P1_") or v not in tag or "stress" not in r:
                continue
            full_f1 = r["test"]["macro_f1"]
            for removed, s in r["stress"].items():
                if s["macro_f1"] is not None:
                    rows.append({
                        "Model": labels.get(v, v),
                        "Removed Modality": removed.lstrip("-"),
                        "Macro F1": f"{s['macro_f1']:.4f}",
                        "ΔF1": f"{s['macro_f1'] - full_f1:+.4f}",
                        "Seed": r.get("seed", "?")
                    })
            break  # one run per variant for the table

    if not rows:
        print("  [SKIP] No stress test data for Table 4.6")
        return
    df = pd.DataFrame(rows)
    md = "### Table 4.6: RQ2 – Robustness gap ΔF1 (missing modalities at test time)\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_6.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_6.csv"), index=False)
    print(f"  Table 4.6: {len(rows)} stress test entries")


def table_4_7(data, out):
    """Table 4.7: RQ3 – leave-one-dataset-out macro F1 and source-to-unseen gap."""
    summary = data.get("summary", {})
    p2 = {t: r for t, r in summary.items() if t.startswith("P2_")}
    if not p2:
        print("  [SKIP] No P2 results for Table 4.7")
        return
    # Also get P1 source performance for the gap calculation
    p1_dg = [r for t, r in summary.items() if t.startswith("P1_") and "dermfusion_dg" in t]
    p1_f1 = np.mean([r["test"]["macro_f1"] for r in p1_dg]) if p1_dg else None

    rows = []
    for tag in sorted(p2):
        r = p2[tag]
        gap = (r["test"]["macro_f1"] - p1_f1) if p1_f1 else None
        rows.append({
            "Held-out Domain": r.get("heldout", "?"),
            "Variant": r.get("variant", "?"),
            "Macro F1": f"{r['test']['macro_f1']:.4f}",
            "AUC": f"{r['test'].get('auc', 0) or 0:.4f}",
            "Source→Unseen Gap": f"{gap:+.4f}" if gap is not None else "—"
        })
    df = pd.DataFrame(rows)
    md = "### Table 4.7: RQ3 – Leave-one-dataset-out macro F1 and source-to-unseen gap\n\n"
    if p1_f1:
        md += f"P1 source macro F1 (DermFusion-DG): {p1_f1:.4f}\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_7.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_7.csv"), index=False)
    print(f"  Table 4.7: {len(rows)} LODO entries")


def table_4_8(data, out):
    """Table 4.8: RQ3 – contribution of each domain-generalisation component.
    In the Kaggle runner, we compare dermfusion_dg (full DG) vs no_dg (no DG at all).
    The full pipeline would have individual component ablations.
    """
    summary = data.get("summary", {})
    stats = data.get("stats", {})

    # For Kaggle runner: compare P2 results of dermfusion_dg vs no_dg
    p2_dg = {t: r for t, r in summary.items() if t.startswith("P2_") and "dermfusion_dg" in t}
    p2_nodg = {t: r for t, r in summary.items() if t.startswith("P2_") and "no_dg" in t}

    if not p2_dg:
        print("  [SKIP] No P2 DG results for Table 4.8")
        return

    rows = []
    # Get domains from DG runs
    domains = sorted(set(r.get("heldout", "") for r in p2_dg.values()))
    for dom in domains:
        dg_f1s = [r["test"]["macro_f1"] for r in p2_dg.values() if r.get("heldout") == dom]
        nodg_f1s = [r["test"]["macro_f1"] for r in p2_nodg.values() if r.get("heldout") == dom]
        dg_mean = np.mean(dg_f1s) if dg_f1s else 0
        nodg_mean = np.mean(nodg_f1s) if nodg_f1s else 0
        rows.append({
            "Held-out Domain": dom,
            "With DG (F1)": f"{dg_mean:.4f}",
            "Without DG (F1)": f"{nodg_mean:.4f}",
            "Δ (DG − No DG)": f"{dg_mean - nodg_mean:+.4f}"
        })

    # Average
    if rows:
        avg_dg = np.mean([float(r["With DG (F1)"]) for r in rows])
        avg_nodg = np.mean([float(r["Without DG (F1)"]) for r in rows])
        rows.append({
            "Held-out Domain": "**Average**",
            "With DG (F1)": f"{avg_dg:.4f}",
            "Without DG (F1)": f"{avg_nodg:.4f}",
            "Δ (DG − No DG)": f"{avg_dg - avg_nodg:+.4f}"
        })

    df = pd.DataFrame(rows)
    md = "### Table 4.8: RQ3 – Contribution of domain-generalisation components\n\n"
    md += "Note: In the Kaggle runner, the full DG bundle (MixStyle + adversarial + CORAL + SupCon) "
    md += "is compared against the no-DG variant. Individual component ablations require the full pipeline.\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_8.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_8.csv"), index=False)
    print(f"  Table 4.8: {len(rows)} DG component entries")


def table_4_9(data, out):
    """Table 4.9: RQ4 – external and held-out performance.
    Since external datasets (MIDAS, SLICE-3D, DDI) are not available in the Kaggle runner,
    we report P2 held-out results as the external evaluation proxy.
    """
    summary = data.get("summary", {})
    stats = data.get("stats", {})

    # Collect P2 results for dermfusion_dg
    p2 = {t: r for t, r in summary.items() if t.startswith("P2_") and "dermfusion_dg" in t}
    # Also get P1 internal test result
    p1 = {t: r for t, r in summary.items() if t.startswith("P1_") and "dermfusion_dg" in t}

    rows = []
    # P1 internal test
    if p1:
        f1s = [r["test"]["macro_f1"] for r in p1.values()]
        aucs = [r["test"].get("auc", 0) or 0 for r in p1.values()]
        ci = stats.get("full_ci", [0, 0])
        rows.append({
            "Dataset": "P1 Internal Test",
            "Type": "Internal",
            "Macro F1": f"{np.mean(f1s):.4f}",
            "95% CI": f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci != [0, 0] else "—",
            "ROC-AUC": f"{np.mean(aucs):.4f}",
            "n": int(np.mean([r["test"].get("n", 0) for r in p1.values()]))
        })

    # P2 held-out domains
    domains = sorted(set(r.get("heldout", "") for r in p2.values()))
    for dom in domains:
        f1s = [r["test"]["macro_f1"] for r in p2.values() if r.get("heldout") == dom]
        aucs = [r["test"].get("auc", 0) or 0 for r in p2.values() if r.get("heldout") == dom]
        ns = [r["test"].get("n", 0) for r in p2.values() if r.get("heldout") == dom]
        rows.append({
            "Dataset": dom,
            "Type": "Held-out (LODO)",
            "Macro F1": f"{np.mean(f1s):.4f}",
            "95% CI": "—",
            "ROC-AUC": f"{np.mean(aucs):.4f}",
            "n": int(np.mean(ns)) if ns else 0
        })

    if not rows:
        print("  [SKIP] No data for Table 4.9")
        return

    df = pd.DataFrame(rows)
    md = "### Table 4.9: RQ4 – External and held-out performance (DermFusion-DG)\n\n"
    md += "Note: Locked external datasets (MIDAS, SLICE-3D, DDI) were not available in the Kaggle runner. "
    md += "The P2 leave-one-dataset-out results serve as held-out evaluation on unseen collections.\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_9.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_9.csv"), index=False)
    print(f"  Table 4.9: {len(rows)} evaluation entries")


def table_4_10(data, out):
    """Table 4.10: RQ4 – calibration and uncertainty."""
    runs = data.get("runs", {})
    rows = []
    for tag in sorted(runs):
        if not tag.startswith("P1_"):
            continue
        r = runs[tag]
        t = r.get("test", {})
        row = {
            "Model": r.get("variant", tag),
            "Seed": r.get("seed", "?"),
            "ECE": f"{t.get('ece', 0):.4f}",
            "Brier": f"{t.get('brier', 0):.4f}",
        }
        if "mc_ece" in t:
            row["MC-ECE"] = f"{t['mc_ece']:.4f}"
        if "entropy_error_auc" in t:
            row["Entropy-Error AUC"] = f"{t['entropy_error_auc']:.4f}"
            row["H(correct)"] = f"{t.get('entropy_correct', 0):.4f}"
            row["H(wrong)"] = f"{t.get('entropy_wrong', 0):.4f}"
        rows.append(row)

    if not rows:
        print("  [SKIP] No calibration data for Table 4.10")
        return
    df = pd.DataFrame(rows)
    md = "### Table 4.10: RQ4 – Calibration and uncertainty\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_10.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_10.csv"), index=False)
    print(f"  Table 4.10: {len(rows)} calibration entries")


def table_4_11(data, out):
    """Table 4.11: RQ4 – skin-tone subgroup performance."""
    runs = data.get("runs", {})
    rows = []
    for tag in sorted(runs):
        if not tag.startswith("P1_"):
            continue
        r = runs[tag]
        fitz = r.get("test", {}).get("fitz", {})
        if not fitz:
            continue
        for grp, m in fitz.items():
            rows.append({
                "Model": r.get("variant", tag),
                "Skin Tone": grp,
                "n": m.get("n", 0),
                "Macro F1": f"{m.get('macro_f1', 0):.4f}",
                "Malignant AUC": f"{m.get('mal_auc', 0):.4f}" if m.get("mal_auc") else "—"
            })

    if not rows:
        print("  [SKIP] No skin-tone data for Table 4.11")
        return
    df = pd.DataFrame(rows)
    md = "### Table 4.11: RQ4 – Skin-tone subgroup performance\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_11.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_11.csv"), index=False)
    print(f"  Table 4.11: {len(rows)} subgroup entries")


def table_4_12(data, out):
    """Table 4.12: Summary of significance tests for headline comparisons."""
    stats = data.get("stats", {})
    if not stats:
        print("  [SKIP] No stats for Table 4.12")
        return
    rows = []
    comparisons = [
        ("no_dg", "DermFusion-DG vs No DG"),
        ("impute_zero", "DermFusion-DG vs Zero Imputation"),
        ("early_fusion", "DermFusion-DG vs Early Fusion"),
        ("late_fusion", "DermFusion-DG vs Late Fusion"),
        ("image_only", "DermFusion-DG vs Image Only"),
    ]
    for v, desc in comparisons:
        if v in stats:
            s = stats[v]
            sig = "***" if s["p"] < 0.001 else ("**" if s["p"] < 0.01 else ("*" if s["p"] < 0.05 else "ns"))
            rows.append({
                "Comparison": desc,
                "ΔF1": f"{s['diff']:+.4f}",
                "95% CI": f"[{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}]",
                "p-value": f"{s['p']:.4f}",
                "Significance": sig
            })
    df = pd.DataFrame(rows)
    md = "### Table 4.12: Summary of significance tests (paired bootstrap, B=2000)\n\n"
    md += df.to_markdown(index=False) + "\n"
    with open(os.path.join(out, "table_4_12.md"), "w") as f:
        f.write(md)
    df.to_csv(os.path.join(out, "table_4_12.csv"), index=False)
    print(f"  Table 4.12: {len(rows)} comparisons")


def generate_extra_figures(data, fig_dir):
    """Generate remaining thesis figures not produced by the notebook."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available for extra figures")
        return

    runs = data.get("runs", {})
    summary = data.get("summary", {})
    stats = data.get("stats", {})

    # ---- Figure 4.1: Macro F1 of all P1 models with error bars ----
    variants_order = ["dermfusion_dg", "no_dg", "impute_zero", "early_fusion", "late_fusion", "image_only"]
    variant_labels = ["DermFusion-DG", "No DG", "Impute Zero", "Early Fusion", "Late Fusion", "Image Only"]
    variant_colors = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0", "#F44336", "#795548"]
    p1_means, p1_stds = [], []
    found_variants = []
    for v, lab, col in zip(variants_order, variant_labels, variant_colors):
        f1s = [r["test"]["macro_f1"] for t, r in summary.items()
               if t.startswith("P1_") and v in t]
        if f1s:
            p1_means.append(np.mean(f1s))
            p1_stds.append(np.std(f1s) if len(f1s) > 1 else 0)
            found_variants.append((lab, col))
    if found_variants:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(found_variants))
        bars = ax.bar(x, p1_means, yerr=p1_stds, capsize=5,
                      color=[c for _, c in found_variants],
                      edgecolor="black", linewidth=0.5, alpha=0.85)
        for i, (m, s) in enumerate(zip(p1_means, p1_stds)):
            ax.text(i, m + s + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([l for l, _ in found_variants], rotation=20, ha="right")
        ax.set_ylabel("Macro F1", fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_title("Figure 4.1: Macro F1 of P1 Models (with error bars across seeds)", fontsize=12)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "fig_4_1_p1_macro_f1.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(fig_dir, "fig_4_1_p1_macro_f1.pdf"), bbox_inches="tight")
        plt.close()
        print("  Figure 4.1: P1 macro F1 bar chart saved")

    # ---- Figure 4.2: Row-normalised confusion matrix of DermFusion-DG ----
    dg_cm = None
    class_names = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"]
    for tag, r in runs.items():
        if tag.startswith("P1_") and "dermfusion_dg" in tag:
            cm = r.get("test", {}).get("confusion_matrix")
            if cm is not None:
                dg_cm = np.array(cm)
                break
    if dg_cm is not None:
        cm_norm = dg_cm.astype(float) / dg_cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        n_classes = len(class_names) if len(class_names) == cm_norm.shape[0] else cm_norm.shape[0]
        display_names = class_names[:n_classes] if n_classes <= len(class_names) else [str(i) for i in range(n_classes)]
        ax.set_xticks(range(n_classes))
        ax.set_xticklabels(display_names, rotation=45, ha="right")
        ax.set_yticks(range(n_classes))
        ax.set_yticklabels(display_names)
        for i in range(n_classes):
            for j in range(n_classes):
                val = cm_norm[i, j]
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True", fontsize=11)
        ax.set_title("Figure 4.2: Row-Normalised Confusion Matrix (DermFusion-DG)", fontsize=12)
        plt.colorbar(im, ax=ax, shrink=0.8, label="Proportion")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "fig_4_2_confusion_matrix.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(fig_dir, "fig_4_2_confusion_matrix.pdf"), bbox_inches="tight")
        plt.close()
        print("  Figure 4.2: Confusion matrix saved")

    # ---- Figure 4.3: Heatmap of ΔF1 (model × removed modalities) ----
    variants = ["dermfusion_dg", "no_dg", "impute_zero", "early_fusion", "late_fusion", "image_only"]
    labels = ["DermFusion-DG", "No DG", "Impute Zero", "Early Fusion", "Late Fusion", "Image Only"]
    removed_keys = ["-derm", "-clin", "-meta", "-derm+clin", "-derm+meta", "-clin+meta"]
    heatmap = np.full((len(variants), len(removed_keys)), np.nan)

    for vi, v in enumerate(variants):
        for tag, r in runs.items():
            if tag.startswith("P1_") and v in tag and "stress" in r:
                full_f1 = r["test"]["macro_f1"]
                for ri, rk in enumerate(removed_keys):
                    if rk in r["stress"] and r["stress"][rk]["macro_f1"] is not None:
                        heatmap[vi, ri] = r["stress"][rk]["macro_f1"] - full_f1
                break

    if not np.isnan(heatmap).all():
        fig, ax = plt.subplots(figsize=(10, 6))
        mask = np.isnan(heatmap)
        hm = np.where(mask, 0, heatmap)
        im = ax.imshow(hm, cmap="RdYlGn", vmin=-0.3, vmax=0.05, aspect="auto")
        ax.set_xticks(range(len(removed_keys)))
        ax.set_xticklabels([k.lstrip("-") for k in removed_keys], rotation=30, ha="right")
        ax.set_yticks(range(len(variants)))
        ax.set_yticklabels(labels)
        for i in range(len(variants)):
            for j in range(len(removed_keys)):
                if not mask[i, j]:
                    ax.text(j, i, f"{heatmap[i,j]:+.3f}", ha="center", va="center", fontsize=8)
                else:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="gray")
        ax.set_title("Figure 4.3: ΔF1 Heatmap (model × removed modalities)", fontsize=12)
        plt.colorbar(im, ax=ax, shrink=0.8, label="ΔF1")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "fig_4_3_delta_f1_heatmap.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(fig_dir, "fig_4_3_delta_f1_heatmap.pdf"), bbox_inches="tight")
        plt.close()
        print("  Figure 4.3: ΔF1 heatmap saved")

    # ---- Figure 4.4: LODO macro F1 with and without DG ----
    p2 = {t: r for t, r in summary.items() if t.startswith("P2_")}
    if p2:
        domains_found = sorted(set(r.get("heldout", "") for r in p2.values()))
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(domains_found))
        width = 0.25
        for offset, (v, lab, col) in enumerate([
            ("dermfusion_dg", "DermFusion-DG", "#2196F3"),
            ("no_dg", "No DG", "#FF9800"),
            ("impute_zero", "Impute Zero", "#4CAF50")
        ]):
            vals = []
            for dom in domains_found:
                f1s = [r["test"]["macro_f1"] for t, r in p2.items()
                       if r.get("heldout") == dom and r.get("variant") == v]
                vals.append(np.mean(f1s) if f1s else 0)
            ax.bar(x + (offset - 1) * width, vals, width, label=lab, color=col, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(domains_found, rotation=15, ha="right")
        ax.set_ylabel("Macro F1"); ax.set_ylim(0, 1)
        ax.set_title("Figure 4.4: Leave-one-dataset-out Macro F1", fontsize=12)
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "fig_4_4_lodo_macro_f1.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(fig_dir, "fig_4_4_lodo_macro_f1.pdf"), bbox_inches="tight")
        plt.close()
        print("  Figure 4.4: LODO bar chart saved")

    # ---- Figure 4.5: Reliability diagram ----
    dg_run = None
    for tag, r in runs.items():
        if tag.startswith("P1_") and "dermfusion_dg" in tag:
            dg_run = r
            break
    if dg_run and "reliability" in dg_run.get("test", {}):
        rel = dg_run["test"]["reliability"]
        bins_mid = [b[0] for b in rel]
        accs = [b[1] if b[1] is not None else 0 for b in rel]
        counts = [b[2] for b in rel]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.bar(bins_mid, accs, width=1/15, alpha=0.6, color="#2196F3", edgecolor="black", label="Accuracy")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.set_xlabel("Confidence", fontsize=11)
        ax.set_ylabel("Accuracy", fontsize=11)
        ax.set_title("Figure 4.5: Reliability Diagram (DermFusion-DG)", fontsize=12)
        ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "fig_4_5_reliability.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(fig_dir, "fig_4_5_reliability.pdf"), bbox_inches="tight")
        plt.close()
        print("  Figure 4.5: Reliability diagram saved")

    # ---- Figure 4.6: Skin-tone subgroup performance ----
    fitz_data = {}
    for tag, r in runs.items():
        if tag.startswith("P1_") and "dermfusion_dg" in tag:
            fitz_data = r.get("test", {}).get("fitz", {})
            break
    if fitz_data:
        groups = list(fitz_data.keys())
        f1s = [fitz_data[g]["macro_f1"] for g in groups]
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(groups, f1s, color=["#FFCC80", "#FFB74D", "#8D6E63"], edgecolor="black")
        ax.set_ylabel("Macro F1")
        ax.set_title("Figure 4.6: Skin-tone Subgroup Performance (DermFusion-DG)", fontsize=12)
        ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, f1s):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "fig_4_6_skin_tone.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(fig_dir, "fig_4_6_skin_tone.pdf"), bbox_inches="tight")
        plt.close()
        print("  Figure 4.6: Skin-tone subgroup chart saved")

    # ---- Figure 4.7: Training and validation macro-F1 and loss curves ----
    training_runs = [(tag, r) for tag, r in runs.items()
                     if tag.startswith("P1_") and "history" in r]
    if training_runs:
        n_runs = len(training_runs)
        fig, axes = plt.subplots(n_runs, 2, figsize=(14, 3.5 * n_runs), squeeze=False)
        for idx, (tag, r) in enumerate(training_runs):
            hist = r["history"]
            epochs = list(range(1, len(hist["train_loss"]) + 1))

            # Loss subplot
            ax_loss = axes[idx, 0]
            ax_loss.plot(epochs, hist["train_loss"], "b-o", markersize=3, label="Train Loss")
            ax_loss.plot(epochs, hist["val_loss"], "r-s", markersize=3, label="Val Loss")
            ax_loss.set_xlabel("Epoch")
            ax_loss.set_ylabel("Loss")
            ax_loss.set_title(tag.replace("P1_", "").replace("_", " ").title(), fontsize=10)
            ax_loss.legend(fontsize=8)
            ax_loss.grid(alpha=0.3)

            # F1 subplot
            ax_f1 = axes[idx, 1]
            ax_f1.plot(epochs, hist["train_f1"], "b-o", markersize=3, label="Train F1")
            ax_f1.plot(epochs, hist["val_f1"], "r-s", markersize=3, label="Val F1")
            ax_f1.set_xlabel("Epoch")
            ax_f1.set_ylabel("Macro F1")
            ax_f1.set_title(tag.replace("P1_", "").replace("_", " ").title(), fontsize=10)
            ax_f1.legend(fontsize=8)
            ax_f1.grid(alpha=0.3)
            ax_f1.set_ylim(0, 1)

        fig.suptitle("Figure 4.7: Training & Validation Loss and Macro F1 Curves", fontsize=14, y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "fig_4_7_training_curves.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(fig_dir, "fig_4_7_training_curves.pdf"), bbox_inches="tight")
        plt.close()
        print(f"  Figure 4.7: Training curves saved ({n_runs} runs)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="Path to results directory")
    args = ap.parse_args()

    if not os.path.isdir(args.results):
        print(f"ERROR: {args.results} is not a directory")
        sys.exit(1)

    table_dir = os.path.join(args.results, "thesis_tables")
    fig_dir = os.path.join(args.results, "thesis_figures")
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print(f"Loading results from: {args.results}")
    data = load(args.results)
    print(f"  summary: {len(data.get('summary', {}))} runs")
    print(f"  runs:    {len(data.get('runs', {}))} detailed")
    print()

    print("Generating thesis tables:")
    table_4_1(data, table_dir)
    table_4_2(data, table_dir)
    table_4_4(data, table_dir)
    table_4_5(data, table_dir)
    table_4_6(data, table_dir)
    table_4_7(data, table_dir)
    table_4_8(data, table_dir)
    table_4_9(data, table_dir)
    table_4_10(data, table_dir)
    table_4_11(data, table_dir)
    table_4_12(data, table_dir)
    print()

    print("Generating additional thesis figures:")
    generate_extra_figures(data, fig_dir)
    print()

    print(f"Done. Tables in: {table_dir}")
    print(f"       Figures in: {fig_dir}")


if __name__ == "__main__":
    main()
