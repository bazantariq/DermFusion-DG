# DermFusion-DG: Step-by-Step Execution Instructions

## For: Tariq Mahmood / Izza Fatima
## Purpose: Run the DermFusion-DG experiments on Kaggle and return results for thesis completion

---

## Overview

This document provides exact steps to execute the DermFusion-DG experiments on Kaggle
and return the results so that Chapters 4 and 5 of the thesis can be completed with
genuine experimental data.

**Total estimated time:** 15–20 minutes of setup + 10–11 hours of Kaggle GPU time

---

## Phase 1: Kaggle Account Setup (5 minutes)

1. Go to [kaggle.com](https://www.kaggle.com) and sign in
2. Verify your Kaggle account has **GPU access** (phone verification required)
3. Check your weekly GPU quota: **Settings** → **Account** → look for "GPU quota"
   - You need ~12 hours of T4 GPU time
   - Kaggle provides 30 hours/week of T4 GPU

## Phase 2: Upload Notebook (2 minutes)

1. Go to [kaggle.com/code](https://www.kaggle.com/code)
2. Click **New Notebook**
3. Click **File** → **Upload Notebook**
4. Select the file: `dermfusion_dg_kaggle.ipynb`
5. The notebook will load with all 19 cells

## Phase 3: Attach Datasets (5 minutes)

### Required Dataset 1: ISIC 2019
1. Click **Add Data** (right sidebar)
2. Search: `isic-2019`
3. Select: **ISIC 2019** by `andrewmvd`
4. Click **Add**

### Required Dataset 2: PAD-UFES-20
1. Click **Add Data** again
2. Search: `skin-cancer`
3. Select: **Skin Cancer** by `mahdavi1202`
4. Click **Add**

### Optional Dataset 3: MILK10k (5th domain)
MILK10k is **not** on Kaggle. To include it:
1. Download from [ISIC Archive](https://api.isic-archive.com/collections/425/)
2. Go to [kaggle.com/datasets](https://www.kaggle.com/datasets) → **New Dataset**
3. Upload the MILK10k images and CSV files
4. Attach the uploaded dataset to this notebook

**If you skip MILK10k:** The notebook will run with 4 domains instead of 5 and log a message.
This is acceptable for the thesis — mention it as a limitation.

## Phase 4: Configure GPU (1 minute)

1. Click **Settings** (right sidebar, gear icon)
2. Under **Accelerator**, select **GPU T4 x2**
3. Set **Internet** to **Off** (not needed; datasets are attached)

## Phase 5: Smoke Test (Recommended — 5 minutes)

Before the full run, do a quick validation:

1. Run cells 1–5 (Environment + Dataset Verification)
2. In cell 8 (Execute), change the config:
   ```python
   # Comment out the full run line:
   # sys.argv = ["dermfusion_kaggle", "--budget_h", "11.0"]

   # Uncomment the smoke test line:
   sys.argv = ["dermfusion_kaggle", "--smoke"]
   ```
3. Run cell 6 (loads the runner code) then cell 8
4. Wait ~5 minutes — it should complete without errors
5. Run cells 9–18 to verify results inspection works

If the smoke test passes, proceed to Phase 6.

## Phase 6: Full Experiment Run (~11 hours)

1. In cell 8, restore the full run config:
   ```python
   sys.argv = ["dermfusion_kaggle", "--budget_h", "11.0"]
   # sys.argv = ["dermfusion_kaggle", "--smoke"]
   ```
2. Click **Run All** (or **Restart & Run All** to start fresh)
3. The notebook will:
   - Build the manifest (~5 min)
   - Cache and deduplicate images (~10 min)
   - Train 12 P1 runs (6 variants × 2 seeds) (~7-8 hours)
   - Train 12-15 P2 runs (LODO) (~2-3 hours)
   - Run statistical tests (~1 min)
4. **You can close the browser.** Kaggle notebooks run in the background.
5. Check progress by reopening the notebook — scroll to the output of cell 8

### If the kernel times out or disconnects:
- **Don't panic.** The notebook is resumable.
- Reopen it and click **Run All** again
- Completed experiments are saved in `summary.json` and will be skipped
- Only remaining experiments will run

## Phase 7: Download Results (2 minutes)

After the notebook completes:

1. Run cells 9–18 (Results Inspection, Figures, P2, Stress Test, Package)
2. Go to the **Output** tab (right sidebar)
3. Download `dermfusion_dg_results.zip`
4. This ZIP contains everything needed for the thesis

## Phase 8: Post-Processing (Optional)

If you have Python locally, run the results-to-thesis converter:

```bash
unzip dermfusion_dg_results.zip -d results/
python results_to_thesis.py --results results/
```

This generates:
- `results/thesis_tables/` — Markdown + CSV for Tables 4.1, 4.4–4.12
- `results/thesis_figures/` — Additional figures 4.3–4.6 in PNG + PDF

## Phase 9: Return Results

Send the following files back (upload them to this Claude conversation):

1. **`dermfusion_dg_results.zip`** — the main results archive
2. **Any screenshots** of the Kaggle environment info (GPU, Python version, etc.)
3. **The Kaggle notebook URL** (if made public or shared)

With these results, Chapters 4 and 5 will be completed using actual experimental data.

---

## What the Experiments Produce

| Output File | Maps to Thesis |
|-------------|---------------|
| `manifest_report.json` | Table 4.1 (dataset composition) |
| `summary.json` (P1 runs) | Table 4.4 (RQ1 performance) |
| `stats.json` | Table 4.5 (ablation), Table 4.12 (significance) |
| P1 stress test | Table 4.6 (RQ2 missing modality) |
| P2 runs | Table 4.7 (RQ3 LODO) |
| P1 calibration | Table 4.10 (RQ4 calibration) |
| P1 Fitzpatrick | Table 4.11 (RQ4 skin-tone) |
| `fig_4_1_*.png` | Figure 4.1 (P1 bar chart) |
| `fig_4_2_*.png` | Figure 4.2 (confusion matrix) |
| `fig_4_7_*.png` | Figure 4.7 (training curves) |

---

## Troubleshooting

### "CUDA out of memory"
- Reduce batch size: in the runner code, change `bs=48` to `bs=32` or `bs=24`
- Or select **GPU T4 x1** instead of x2 and reduce batch size to 24

### "No module named 'timm'"
- Cell 2 should auto-install it. If it fails, add a cell before it:
  ```python
  !pip install timm scikit-learn scipy
  ```

### "Dataset not found"
- Verify datasets are attached (check `/kaggle/input/` contents)
- Run cell 4 (Dataset Verification) to see which files are found

### Kernel keeps disconnecting
- Save the notebook, then click **Save & Run All (Commit)**
- This runs the entire notebook in the background even if you close the browser
- Check the **Versions** tab for the completed run

### Time budget exceeded
- The notebook stops gracefully when the budget runs out
- Remaining experiments can be run in a second session (the notebook resumes)
- Prioritise: P1 experiments first, then P2

---

## External Test Datasets (Future Work)

Three external datasets require separate access:

| Dataset | Access | Status |
|---------|--------|--------|
| MIDAS | [Stanford AIMI](https://aimi.stanford.edu/datasets/mra-midas) | Requires access request |
| DDI | [Stanford AIMI](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images) | Requires access request |
| SLICE-3D | [ISIC 2024 Challenge](https://challenge2024.isic-archive.com) | Closed competition |

These are for **Table 4.9 (RQ4 external performance)** and can be evaluated separately
after the main experiments complete. The trained model checkpoints are saved and can be
loaded for external evaluation.
