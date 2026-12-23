# VitaStress feature data

Each row represents a 30-second window. Consecutive windows within a task start 15 seconds apart. The export contains **2,293 windows from 21 participants**. [VitaStress v1.1 recordings](https://doi.org/10.5281/zenodo.22206150) · [Preprocessing notebook](../notebooks/02_Data_Preprocessing_Pipeline.ipynb)

## Files and splits

| Data | Participants | Rows | Unscaled | Standardized |
|---|---:|---:|---|---|
| Full export | 21 | 2,293 | [all_features.csv](all_features.csv) | Fit within each fold |
| Training | 15 | 1,635 | [train_features.csv](train_features.csv) | [train_scaled.csv](train_scaled.csv) |
| Validation | 3 | 327 | [val_features.csv](val_features.csv) | [val_scaled.csv](val_scaled.csv) |
| Test | 3 | 331 | [test_features.csv](test_features.csv) | [test_scaled.csv](test_scaled.csv) |

[Notebook 08](../notebooks/08_Group_Cross_Validation.ipynb) starts from the full unscaled export and creates new participant groups for each fold. The standardized files use the fixed training split for notebooks 05b–07. Keep all windows from a participant together when creating new splits.

## Labels and columns

| Label | Condition | Task | Windows |
|---:|---|---|---:|
| 0 | `neutral` | Rest | 817 |
| 1 | `physical` | Exercise | 672 |
| 2 | `cognitive_stress` | Mental arithmetic | 408 |
| 3 | `socio_evaluative_stress` | Public speaking | 396 |

Each CSV has 50 columns. The five metadata columns are `participant_id`, `window_start`, `window_end`, `condition` and `label`. Use the ordered predictor lists in [dataset_metadata.json](dataset_metadata.json) to keep the two sensor branches aligned.

| Sensor | Statistics | Features |
|---|---|---:|
| Heart rate | Mean, standard deviation, minimum, maximum, range | 5 |
| Skin temperature | Mean, standard deviation, minimum, maximum, slope | 5 |
| Core body temperature | Mean and standard deviation | 2 |
| Heat flux, bioimpedance and PPG | Mean, standard deviation, minimum and maximum for each | 12 |
| Acceleration along three axes and magnitude | Mean, standard deviation, minimum, maximum and range for each | 20 |
| Acceleration | Root mean square | 1 |

## Load the fixed training split

Run this example from the repository root.

```python
import json
from pathlib import Path
import pandas as pd

folder = Path("preprocessed_data")
metadata = json.loads((folder / "dataset_metadata.json").read_text(encoding="utf-8"))
train = pd.read_csv(folder / "train_scaled.csv")
physiology = train[metadata["physiological_features"]]
motion = train[metadata["motion_features"]]
labels = train["label"]
assert physiology.shape == (1635, 24)
assert motion.shape == (1635, 21)
```
