# Automated ACL Tear Segmentation and Severity Quantification from MRI

Jupyter notebook project exploring knee MRI scans from **MRNet-v1.0** across **coronal**, **axial**, and **sagittal** planes for Anterior Cruciate Ligament (ACL) localization, segmentation, and tear severity classification.

## Files
- `MRI_(4)_(1).ipynb` — Full 46-cell analysis notebook with saved visual outputs and reports.

## Dataset
- **MRNet-v1.0** (not bundled in this repository due to size).
  - `train-acl.csv`: `1,130` labeled cases (`2`: `47.96%`, `0`: `42.39%`, `1`: `9.65%`)
  - MRI volumes: `1,130` `.npy` scans per plane (`coronal`, `axial`, `sagittal`)
- Update the hardcoded local dataset path (`C:/Users/pavan/OneDrive/Desktop/MRNet-v1.0/...`) inside the notebook before re-running.

## Pipeline Overview
1. **MRI Data Exploration** — Load `train-acl.csv` and inspect multi-plane `.npy` slices (`coronal`, `axial`, `sagittal`).
2. **ACL Localization** — YOLOv8 (`ultralytics`) slice-level localization.
3. **Segmentation & Severity Classification** — Hybrid Transformer-Enhanced U-Net++ (`Trans-U-Net++`) implementation in PyTorch, CNN/GNN experiments, cross-validation, ROC/PR curves, and view-aware diagnosis reports (`Normal`, `Partial Tear`, `Complete Tear`).

## Environment & Dependencies
The saved notebook outputs were recorded with:
- Python 3
- `torch` (`2.9.0+cpu`), `timm` (`1.0.21`), `ultralytics` (`8.3.221`)
- `tensorflow` / `keras`, `opencv-python`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `ipywidgets`, `tqdm`

## How to Run
1. Download **MRNet-v1.0** and place it in a local folder (or mount it in Google Colab).
2. Install the required dependencies above.
3. Replace `C:/Users/pavan/OneDrive/Desktop/MRNet-v1.0/` in `MRI_(4)_(1).ipynb` with your dataset directory.
4. Execute cells sequentially (a GPU runtime is recommended for training).

## Notes on Saved Demo Cells
Some cells in the notebook use simulated or hardcoded values for illustration rather than live model runs:
- **Cell 10 (Model Benchmarking Leaderboard):** generated via `np.random.uniform(...)` (`seed = 42`).
- **Cell 41 (Segmentation & Statistical Validation):** uses synthetic binary masks and hardcoded volume arrays.
- **Cells 43–45 (Comparison Bar Charts):** plot hardcoded metric lists.
