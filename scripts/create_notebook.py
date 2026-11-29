"""Create a Kaggle-ready .ipynb notebook from dermfusion_kaggle.py."""
import json

cells = []

def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.split("\n")
                  if isinstance(source, str) else source})

def code(source, **kw):
    cells.append({"cell_type": "code", "metadata": kw.get("metadata", {}),
                  "source": source.split("\n") if isinstance(source, str) else source,
                  "outputs": [], "execution_count": None})

# ---- Title ----
md("""# DermFusion-DG: Kaggle Experiment Runner

**Thesis:** DermFusion-DG: A Missing-Modality-Aware Multimodal Fusion and Domain Generalisation
Framework for Robust Skin Cancer Classification

**Author:** Izza Fatima | **Supervisor:** Dr. Mudasir Mahmood | **Institution:** GRIC, Gomal University

---

## Required Kaggle Datasets (attach as inputs)
1. **ISIC 2019** → `andrewmvd/isic-2019`
2. **PAD-UFES-20** → `mahdavi1202/skin-cancer`
3. **MILK10k** → *(optional)* Upload as private dataset from ISIC Archive

## Configuration
- **GPU:** T4 ×2 (Kaggle free tier)
- **Budget:** ~11 hours
- **Seeds:** [0, 1]
- **Variants:** 6 (dermfusion_dg, no_dg, impute_zero, early_fusion, late_fusion, image_only)
- **Protocols:** P1 (stratified grouped CV), P2 (leave-one-dataset-out)
""")

# ---- Environment check ----
md("## 1. Environment Setup and Verification")

code("""import subprocess, sys
# Ensure required packages
for pkg in ["timm", "scikit-learn", "scipy", "Pillow"]:
    try:
        __import__(pkg.replace("-", "_").split("[")[0])
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
print(f"Python:  {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA:    {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:     {torch.cuda.get_device_name(0)}")
    print(f"Memory:  {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
""")

# ---- Verify datasets ----
md("## 2. Dataset Verification")

code("""import os, glob

datasets = {
    "ISIC 2019": "ISIC_2019_Training_GroundTruth.csv",
    "MILK10k": "*MILK10k*GroundTruth*.csv",
    "PAD-UFES-20": "metadata.csv",
}

for name, pattern in datasets.items():
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if hits:
        print(f"  ✅ {name}: {hits[0]}")
    else:
        print(f"  ⚠️  {name}: NOT FOUND (pattern: {pattern})")

# Count total images
n_jpg = len(glob.glob("/kaggle/input/**/*.jpg", recursive=True))
n_png = len(glob.glob("/kaggle/input/**/*.png", recursive=True))
print(f"\\nTotal images found: {n_jpg} JPG + {n_png} PNG = {n_jpg + n_png}")
""")

# ---- Main runner (read from file) ----
md("""## 3. DermFusion-DG Runner

The cell below contains the complete self-contained runner code.
It performs:
1. **Manifest building** — loads and standardises all datasets
2. **Image caching and deduplication** — 256-bit dHash, Hamming ≤ 10
3. **Model training** — ConvNeXt-Tiny backbone, multimodal fusion, DG losses
4. **Evaluation** — macro F1, balanced accuracy, AUC, ECE, Brier, skin-tone subgroups
5. **Statistical testing** — paired bootstrap, confidence intervals
""")

with open("dermfusion_kaggle.py") as f:
    runner_code = f.read()

code(runner_code)

# ---- Execute ----
md("## 4. Execute Experiments")

code("""# Run the full experiment plan
# --smoke flag: quick test with tiny subset (remove for real experiments)
# --budget_h: time budget in hours (11.0 default for Kaggle GPU session)

import sys
sys.argv = ["dermfusion_kaggle", "--budget_h", "11.0"]  # Remove --smoke for full run
# sys.argv = ["dermfusion_kaggle", "--smoke"]  # Uncomment for quick validation

main()
""")

# ---- Results inspection ----
md("## 5. Results Inspection")

code("""import json, os, glob
import numpy as np

results_dir = "/kaggle/working/results"

# Load summary
if os.path.exists(f"{results_dir}/summary.json"):
    summary = json.load(open(f"{results_dir}/summary.json"))
    print(f"Completed runs: {len(summary)}")
    print("\\n{'Tag':<45} {'Val F1':>8} {'Test F1':>8} {'Test AUC':>8}")
    print("-" * 75)
    for tag, r in sorted(summary.items()):
        vf1 = r.get("best_val_f1", 0)
        tf1 = r.get("test", {}).get("macro_f1", 0)
        auc = r.get("test", {}).get("auc", 0) or 0
        print(f"{tag:<45} {vf1:8.4f} {tf1:8.4f} {auc:8.4f}")
else:
    print("No summary.json found — experiments may not have completed.")

# Load manifest report
if os.path.exists(f"{results_dir}/manifest_report.json"):
    print("\\n--- Manifest Report ---")
    rep = json.load(open(f"{results_dir}/manifest_report.json"))
    print(f"Total rows: {rep['rows']}")
    print(f"Near-duplicates removed: {rep['removed_near_duplicates']}")
    for dom, counts in rep.get("by_domain_class", {}).items():
        total = sum(counts.values())
        print(f"  {dom}: {total} samples")

# Load stats
if os.path.exists(f"{results_dir}/stats.json"):
    print("\\n--- Statistical Tests ---")
    stats = json.load(open(f"{results_dir}/stats.json"))
    if "full_ci" in stats:
        print(f"DermFusion-DG macro F1 95% CI: [{stats['full_ci'][0]:.4f}, {stats['full_ci'][1]:.4f}]")
    for v in ["no_dg", "impute_zero", "early_fusion", "late_fusion", "image_only"]:
        if v in stats:
            s = stats[v]
            sig = "***" if s["p"] < 0.001 else ("**" if s["p"] < 0.01 else ("*" if s["p"] < 0.05 else "ns"))
            print(f"  vs {v}: Δ={s['diff']:+.4f} CI=[{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}] p={s['p']:.4f} {sig}")
""")

# ---- Figures ----
md("## 6. Generate Thesis Figures and Tables")

code("""import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, os, glob

results_dir = "/kaggle/working/results"
fig_dir = "/kaggle/working/figures"
os.makedirs(fig_dir, exist_ok=True)

summary = json.load(open(f"{results_dir}/summary.json")) if os.path.exists(f"{results_dir}/summary.json") else {}

# ---- Figure 4.1: Macro F1 of all P1 models with error bars ----
p1_runs = {tag: r for tag, r in summary.items() if tag.startswith("P1_")}
variants = ["dermfusion_dg", "no_dg", "impute_zero", "early_fusion", "late_fusion", "image_only"]
labels = ["DermFusion-DG", "No DG", "Impute Zero", "Early Fusion", "Late Fusion", "Image Only"]

means, stds = [], []
for v in variants:
    f1s = [r["test"]["macro_f1"] for tag, r in p1_runs.items() if v in tag]
    means.append(np.mean(f1s) if f1s else 0)
    stds.append(np.std(f1s) if len(f1s) > 1 else 0)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(len(variants)), means, yerr=stds, capsize=5,
              color=["#2196F3", "#FF9800", "#4CAF50", "#9C27B0", "#F44336", "#795548"],
              edgecolor="black", linewidth=0.5)
ax.set_xticks(range(len(variants)))
ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=10)
ax.set_ylabel("Macro F1", fontsize=12)
ax.set_title("Figure 4.1: Macro F1 of P1 Models (with seed error bars)", fontsize=13)
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.3)
for b, m in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{m:.3f}",
            ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(f"{fig_dir}/fig_4_1_p1_macro_f1.png", dpi=300, bbox_inches="tight")
plt.savefig(f"{fig_dir}/fig_4_1_p1_macro_f1.pdf", bbox_inches="tight")
plt.show()
print(f"Saved: {fig_dir}/fig_4_1_p1_macro_f1.png")

# ---- Figure 4.2: Confusion matrix of DermFusion-DG ----
dg_run = None
for tag, r in p1_runs.items():
    if "dermfusion_dg" in tag:
        run_file = f"{results_dir}/runs/{tag}.json"
        if os.path.exists(run_file):
            dg_run = json.load(open(run_file))
            break

if dg_run and "confusion" in dg_run.get("test", {}):
    cm = np.array(dg_run["test"]["confusion"])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"]
    ax.set_xticks(range(8)); ax.set_xticklabels(CLASSES, fontsize=9)
    ax.set_yticks(range(8)); ax.set_yticklabels(CLASSES, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=11); ax.set_ylabel("True", fontsize=11)
    ax.set_title("Figure 4.2: Row-normalised Confusion Matrix (DermFusion-DG)", fontsize=12)
    for i in range(8):
        for j in range(8):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color=color)
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/fig_4_2_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{fig_dir}/fig_4_2_confusion_matrix.pdf", bbox_inches="tight")
    plt.show()
    print(f"Saved: {fig_dir}/fig_4_2_confusion_matrix.png")

# ---- Figure 4.7: Training curves for all runs ----
run_files = sorted(glob.glob(f"{results_dir}/runs/P1_*.json"))
if run_files:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for rf in run_files:
        r = json.load(open(rf))
        tag = r.get("tag", os.path.basename(rf).replace(".json", ""))
        curves = r.get("curves", [])
        if not curves:
            continue
        eps = [c["epoch"] for c in curves]
        axes[0].plot(eps, [c["val_macro_f1"] for c in curves], label=tag, alpha=0.7)
        axes[1].plot(eps, [c["val_loss"] for c in curves], label=tag, alpha=0.7)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Macro F1")
    axes[0].set_title("Validation Macro F1"); axes[0].legend(fontsize=6, ncol=2)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].set_title("Validation Loss"); axes[1].legend(fontsize=6, ncol=2)
    axes[1].grid(alpha=0.3)
    plt.suptitle("Figure 4.7: Training and Validation Curves for All P1 Runs", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/fig_4_7_training_curves.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{fig_dir}/fig_4_7_training_curves.pdf", bbox_inches="tight")
    plt.show()
    print(f"Saved: {fig_dir}/fig_4_7_training_curves.png")

print("\\nAll figures generated.")
""")

# ---- P2 LODO analysis ----
md("## 7. Leave-One-Dataset-Out (P2) Analysis")

code("""import json, os
import numpy as np

results_dir = "/kaggle/working/results"
summary = json.load(open(f"{results_dir}/summary.json")) if os.path.exists(f"{results_dir}/summary.json") else {}

p2_runs = {tag: r for tag, r in summary.items() if tag.startswith("P2_")}
if p2_runs:
    print("Leave-One-Dataset-Out (P2) Results")
    print(f"{'Held-out Domain':<20} {'Variant':<20} {'Test Macro F1':>12} {'Test AUC':>10}")
    print("-" * 65)
    for tag in sorted(p2_runs):
        r = p2_runs[tag]
        h = r.get("heldout", "?")
        v = r.get("variant", "?")
        f1 = r["test"]["macro_f1"]
        auc = r["test"].get("auc", None) or 0
        print(f"{h:<20} {v:<20} {f1:12.4f} {auc:10.4f}")
else:
    print("No P2 runs found.")
""")

# ---- Stress test (missing modality) ----
md("## 8. Missing-Modality Stress Test (P4)")

code("""import json, os, glob

results_dir = "/kaggle/working/results"
run_files = sorted(glob.glob(f"{results_dir}/runs/P1_*.json"))

print("Missing-Modality Stress Test (ΔF1 from full model)")
print(f"{'Variant':<20} {'Removed':<15} {'Macro F1':>10} {'ΔF1':>10}")
print("-" * 60)

for rf in run_files:
    r = json.load(open(rf))
    if "stress" not in r:
        continue
    tag = r.get("tag", "")
    full_f1 = r["test"]["macro_f1"]
    for removed, s in r["stress"].items():
        if s["macro_f1"] is not None:
            delta = s["macro_f1"] - full_f1
            print(f"{r['variant']:<20} {removed:<15} {s['macro_f1']:10.4f} {delta:+10.4f}")
""")

# ---- Download results ----
md("## 9. Package Results for Download")

code("""import shutil, os

# Package all results for download
out_archive = "/kaggle/working/dermfusion_dg_results"
if os.path.exists(out_archive):
    shutil.rmtree(out_archive)
shutil.copytree("/kaggle/working/results", out_archive)

if os.path.exists("/kaggle/working/figures"):
    shutil.copytree("/kaggle/working/figures", f"{out_archive}/figures")

shutil.make_archive(out_archive, "zip", out_archive)
print(f"Results archived: {out_archive}.zip")
print(f"Download from Kaggle Output tab.")
""")

# ---- Build notebook ----
nb = {
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        },
        "kaggle": {
            "accelerator": "gpu",
            "dataSources": [
                {"sourceId": 0, "sourceType": "datasetVersion",
                 "datasetSlug": "isic-2019", "ownerSlug": "andrewmvd"},
                {"sourceId": 0, "sourceType": "datasetVersion",
                 "datasetSlug": "skin-cancer", "ownerSlug": "mahdavi1202"}
            ],
            "isGpuEnabled": True, "isInternetEnabled": False
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4,
    "cells": cells
}

with open("dermfusion_dg_kaggle.ipynb", "w") as f:
    json.dump(nb, f, indent=1)

print(f"Notebook created: dermfusion_dg_kaggle.ipynb ({len(cells)} cells)")
