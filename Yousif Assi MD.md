# NDM – ASD Gait Classification (Body-Movement Dataset)

## 1. Goal
Classify children as **ASD** or **Typical** from how they walk and move, using Kinect body-tracking data. This is my part of the NDM senior project: the body-movement (gait) dataset.

## 2. Dataset
- **Source:** Dryad, doi:10.5061/dryad.s7h44j150 → `Final_dataset.xlsx`
- **Size:** 800 rows × 1259 features + `class` label (A = ASD, T = Typical)
- **Features:** Kinect v2 skeleton data: joint positions (hands, wrists, elbows, hips, ankles, head) and angles/distances between joints, averaged over each walk
- **Balance:** 400 ASD rows, 400 Typical rows
- **Important detail:** each recording appears as **8 rows** (original + 7 augmented copies), giving 100 recordings → **88 children** after merging near-identical recordings

## 3. Pipeline (team leader's steps)

| # | Step | What was done |
|---|------|---------------|
| 1 | Cleaning | Converted all columns to numbers, filled missing values with the median, dropped constant columns. No missing values or constant columns were found |
| 2 | EDA | Class balance chart, box plots of the 6 features most linked to the class, correlation heatmap of the top 20 features (`eda.png`) |
| 3 | Split | **70 / 15 / 15 by child**: 61 train, 13 validation, 14 test children (560 / 120 / 120 rows) |
| 4 | Normalization | `StandardScaler`, fitted on the training set only |
| 5 | Models | **Random Forest** (300 trees) and **SVM with RBF kernel** (C = 1) |
| 6 | Evaluation | Accuracy, Precision, Recall, F1 + confusion matrices (`results.csv`, `confusion_matrices.png`) |
| 7 | Demo | Best model saved to `model.joblib`; `demo.py` predicts unseen test children |

### Why split by child?
Because every child appears 8 times, a normal random split puts copies of the same child in both train and test. The model then "recognises" the child instead of learning ASD patterns, giving a **fake ~99 % accuracy**. Splitting by child keeps the test honest.

## 4. EDA findings
- Classes are perfectly balanced, so no resampling was needed.
- The strongest features are **vertical (y) positions of the right hand, wrist, thumb and elbow**: ASD children show clearly different values.
- Many features are highly correlated with each other (redundant Kinect measurements).

## 5. Results (test set: 14 unseen children, 120 rows)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.817 | 0.862 | 0.781 | 0.820 |
| **SVM (RBF)** | **0.883** | **0.879** | **0.906** | **0.892** |

**Confusion matrix (SVM, test set):**

|  | Predicted Typical | Predicted ASD |
|---|---|---|
| **True Typical** | 48 | 8 |
| **True ASD** | 6 | 58 |

**Best model: SVM (RBF).** It catches about 91 % of ASD cases (recall) with few false alarms. The demo got 5 of 6 test recordings right.

## 6. Limitations
- **Small test set:** only 14 children, so the scores can shift by a few points with a different split.
- **Possible height effect:** the top features are vertical joint positions, which also reflect how tall a child is. Part of the score may come from body size rather than movement.
- **Inferred child IDs:** the dataset has no child ID column; children were identified by merging near-identical recordings.

## 7. Files
| File | Purpose |
|---|---|
| `asd_gait_simple.py` | Full pipeline (cleaning → evaluation) |
| `demo.py` | Loads the model and predicts 3 ASD + 3 Typical test recordings |
| `Final_dataset.xlsx` | The dataset |
| `eda.png` | EDA plots |
| `confusion_matrices.png` | Confusion matrices for both models |
| `results.csv` | Validation + test metrics |
| `model.joblib` | Saved SVM + scaler |

**Run:**
```
pip install pandas openpyxl scikit-learn matplotlib joblib scipy
python asd_gait_simple.py Final_dataset.xlsx
python demo.py Final_dataset.xlsx
```
