# Adaptive multimodal stress-state recognition on VitaStress

Can a learned gate combine wrist motion and physiological signals more effectively than either sensor group alone? We compared seven models on 21 participants performing four tasks. **Late fusion had the highest mean accuracy (83.47%)**, closely followed by motion alone (83.38%). **Motion alone had the highest macro F1 (0.7878)**, which gives each task equal weight.

[Final paper](report/ML%20Final%20Report.pdf) · [Seven-fold experiment](notebooks/08_Group_Cross_Validation.ipynb) · [Results by fold](outputs/results/cv_7fold_all_folds.csv)

## Seven-fold results

Each fold holds out three participants for testing. Of the other 18, the last three in sorted participant ID order form the validation group and the remaining 15 supply training data. Every participant appears in a test group once. Notebook 08 fits the median imputer and standard scaler on each fold’s training rows and selects neural checkpoints by validation macro F1.

| Model | Accuracy (mean ± SD) | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|
| Physiology only, random forest | 61.07% ± 9.71% | 0.5288 | 54.16% |
| Motion only, random forest | 83.38% ± 3.29% | **0.7878** | **78.68%** |
| Early concatenation, random forest | 82.95% ± 3.27% | 0.7764 | 77.53% |
| Late fusion, random forests | **83.47% ± 4.13%** | 0.7770 | 77.91% |
| Concatenation, multilayer perceptron | 77.84% ± 7.61% | 0.7257 | 73.02% |
| Original gated fusion | 76.91% ± 6.97% | 0.7195 | 73.01% |
| Context-aware gated fusion | 77.70% ± 7.30% | 0.7265 | 73.74% |

Each fold contributes equally to the means. The standard deviation describes variation across folds. The 0.08 percentage point gap (before rounding the two means) between late fusion and motion alone is small relative to that variation. [Full metric summary](outputs/results/cv_7fold_summary.csv)

## What the gate learns

Early fusion joins all 45 features before training one classifier. Late fusion trains a separate random forest on each sensor group and averages their four class probabilities with equal weights.

The neural models encode each sensor group into a 32-dimensional vector. The original gate reads both vectors and produces one weight per dimension for each window. Each weight controls how much physiology contributes to that component of the combined representation. The classifier uses the combined vector to predict the task.

The context-aware version also passes the standardized sensor features to the gate. Its training loss gives extra weight to arithmetic and public speaking. The training schedule and seed also differ, so this experiment measures the combined effect of those changes.

Mean accuracy rose from 76.91% to 77.70% across the two gates. Arithmetic F1 improved from 0.5685 to 0.6251, while speaking F1 fell from 0.5607 to 0.5172. [Per-class results](outputs/results/cv_7fold_per_class_f1.csv)

## Run the comparison

The repository includes the processed data. To reproduce the table, open [notebook 08](notebooks/08_Group_Cross_Validation.ipynb) directly. It trains all seven models from `preprocessed_data/all_features.csv` and `dataset_metadata.json`.

**Google Colab** — Copy the repository contents into a Google Drive folder. The notebooks default to `MyDrive/ML project - Personal`. If you use another folder, replace that path throughout the notebook. Mount Drive when prompted and run the cells in order.

**Local Jupyter** — From the repository root, install the dependencies and launch JupyterLab.

```sh
python -m pip install jupyterlab numpy pandas scikit-learn torch matplotlib seaborn joblib
python -m jupyter lab
```

In notebook 08, replace the first Colab setup cell with the following code, then run all cells.

```python
from pathlib import Path

BASE = Path.cwd()
if BASE.name == "notebooks":
    BASE = BASE.parent
assert (BASE / "preprocessed_data" / "all_features.csv").is_file()
```

Notebook 08 rewrites its comparison files in [results](outputs/results/) and [plots](outputs/plots/). Neural scores can vary between runs because the notebook constructs the networks before setting the training seed. To check the saved scores without retraining, run this from the repository root.

```python
import pandas as pd

folds = pd.read_csv("outputs/results/cv_7fold_all_folds.csv")
metrics = folds.groupby("Model")[["Accuracy", "Macro F1", "Balanced Accuracy"]].mean()
metrics[["Accuracy", "Balanced Accuracy"]] *= 100
print(metrics.sort_values("Accuracy", ascending=False).round(4))
```

## Notebook guide

| Notebook | Purpose |
|---|---|
| [02 · Preprocessing](notebooks/02_Data_Preprocessing_Pipeline.ipynb) | Rebuild features from raw participant folders under `data/`. |
| [03 · Physiology](notebooks/03_Model_Physiological_Only.ipynb) and [04 · Motion](notebooks/04_Model_Motion_Only.ipynb) | Train the single-modality random forests. |
| [05 · Concatenation](notebooks/05_Model_Concatenation_Baseline.ipynb) and [05b · Concatenation MLP](notebooks/05b_Model_ConcatMLP_Baseline.ipynb) | Compare a forest and a neural network on all features. |
| [06 · Original gate](notebooks/06_Model_Gated_Fusion.ipynb) and [06b · Context-aware gate](notebooks/06b_Model_Upgraded_Gated_Fusion.ipynb) | Train the two neural gates and inspect their weights. |
| [07 · Late fusion](notebooks/07_Model_Late_Fusion_Baseline.ipynb) | Average predictions from the saved single-modality forest and MLP [checkpoints](outputs/models/). |
| [08 · Group cross-validation](notebooks/08_Group_Cross_Validation.ipynb) | Compare seven models across all participants. |

Notebooks 03–07 use a single fixed split. For example, the context-aware gate scored 78.25% on its 331 test windows. The seven-fold mean above covers all 21 people. For local use, replace any additional hardcoded Drive paths in the earlier notebooks with paths relative to `BASE`. [Fixed-split results](outputs/results/final_project_model_comparison_v2.csv)

## Data and scope

[VitaStress v1.1](https://doi.org/10.5281/zenodo.22206150) provides wrist recordings from a controlled study. We extracted 2,293 overlapping 30-second windows with a 15-second step. Each contains 24 physiological and 21 motion features. The labels identify the assigned task. The study leaves open how well the models generalize to everyday stress or new devices. [Data files, labels and feature definitions](preprocessed_data/README.md)

CS-245 Machine Learning, BSCS-14C, NUST SEECS · Warda Rafi, Suleman Asghar and Tayyab Mumtaz
