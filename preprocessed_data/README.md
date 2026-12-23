# Preprocessed VitaStress Dataset for Model Training

This folder contains the complete, leak-free, preprocessed datasets extracted from the **VitaStress v1.1** multimodal wearable dataset. All data has been synchronized, windowed (30-second windows with 50% overlap), and partitioned using a subject-independent strategy.

---

## 📁 Files in This Directory

| File Name | Rows | Columns | Intended Use / Recommended Models |
|:---|:---|:---|:---|
| `train_scaled.csv` | 1,642 | 50 | **Neural Networks (Gated Fusion)**, Multi-Layer Perceptrons, SVMs (features standardized using zero-leakage training scaler). |
| `val_scaled.csv` | 327 | 50 | Model validation, early stopping, and hyperparameter tuning for neural nets. |
| `test_scaled.csv` | 331 | 50 | Final unbiased evaluation of Gated Fusion and baseline neural networks. |
| `train_features.csv` | 1,642 | 50 | **Tree Baselines (Random Forest, XGBoost, Decision Trees)** using unscaled raw physical units. |
| `val_features.csv` | 327 | 50 | Validation for tree baselines. |
| `test_features.csv` | 331 | 50 | Final evaluation of tree baselines. |
| `all_features.csv` | 2,300 | 50 | Complete dataset across all 21 participants (useful for Leave-One-Subject-Out Cross-Validation). |
| `dataset_metadata.json` | - | - | Machine-readable feature lists (`phys_cols`, `motion_cols`), label mappings, participant IDs per split, and scaling constants. |

---

## 🏷️ Class Labels Mapping

| Label ID | Condition Name | Description |
|:---:|:---|:---|
| `0` | `neutral` | Baseline resting state (10 min reference). |
| `1` | `physical` | Physical exertion condition (treadmill / walking). |
| `2` | `cognitive_stress` | Mental arithmetic stressor. |
| `3` | `socio_evaluative_stress` | Trier Social Stress Test (TSST) public speaking stressor. |

---

## 🧠 Modality Feature Branches (45 Total Features)

### 1. Physiological Branch (`phys_*` — 24 features)
Used for the **Physiological Baseline Model** and **Branch 1** of Gated Fusion:
* **Pulse Rate (Heart Rate)**: `phys_hr_mean`, `phys_hr_std`, `phys_hr_min`, `phys_hr_max`, `phys_hr_range`
* **Skin Temperature**: `phys_temp_mean`, `phys_temp_std`, `phys_temp_min`, `phys_temp_max`, `phys_temp_slope`
* **Core Body Temp & Heat Flux**: `phys_cbt_mean`, `phys_cbt_std`, `phys_heatflux_mean`, `phys_heatflux_std`
* **Bioimpedance / EDA**: `phys_bioz_mean`, `phys_bioz_std`, `phys_bioz_min`, `phys_bioz_max`, `phys_bioz_range`, `phys_bioz_diff`
* **Photoplethysmography (PPG)**: `phys_ppg_mean`, `phys_ppg_std`, `phys_ppg_range`, `phys_ppg_rms`

### 2. Motion Branch (`motion_*` — 21 features)
Used for the **Motion Baseline Model** and **Branch 2** of Gated Fusion:
* **Accelerometer X-axis**: `motion_acc_x_mean`, `motion_acc_x_std`, `motion_acc_x_min`, `motion_acc_x_max`, `motion_acc_x_rms`
* **Accelerometer Y-axis**: `motion_acc_y_mean`, `motion_acc_y_std`, `motion_acc_y_min`, `motion_acc_y_max`, `motion_acc_y_rms`
* **Accelerometer Z-axis**: `motion_acc_z_mean`, `motion_acc_z_std`, `motion_acc_z_min`, `motion_acc_z_max`, `motion_acc_z_rms`
* **3D Acceleration Magnitude ($A = \sqrt{x^2+y^2+z^2}$)**: `motion_acc_mag_mean`, `motion_acc_mag_std`, `motion_acc_mag_min`, `motion_acc_mag_max`, `motion_acc_mag_rms`, `motion_acc_mag_range`

### 3. Metadata Columns (Non-Predictive)
* `participant_id`: String ID of participant (for subject-independent grouping).
* `window_start`, `window_end`: ISO 8601 timestamps of the 30-second window.
* `condition`: String label (`neutral`, `physical`, `cognitive_stress`, `socio_evaluative_stress`).
* `label`: Integer target (`0`, `1`, `2`, `3`).

---

## 🚀 Quick Start: Loading Data in Python

```python
import json
import pandas as pd

# 1. Load scaled datasets (ready for Gated Fusion)
train_df = pd.read_csv("preprocessed_data/train_scaled.csv")
val_df = pd.read_csv("preprocessed_data/val_scaled.csv")
test_df = pd.read_csv("preprocessed_data/test_scaled.csv")

# 2. Load feature column names
with open("preprocessed_data/dataset_metadata.json", "r") as f:
  meta = json.load(f)

phys_cols = meta["physiological_features"]  # 24 features
motion_cols = meta["motion_features"]  # 21 features

# 3. Prepare inputs for Gated Fusion
X_train_phys = train_df[phys_cols].values
X_train_motion = train_df[motion_cols].values
y_train = train_df["label"].values
```
