# NDM – ASD Eye-Gaze Classification (Gaze4ASD Dataset)

**Name:** Salma Mohamed
**ID:** 202300537

## 1. Goal
Classify children as **ASD** or **Typical (TD)** from how they look at pictures of people, using eye-tracking data. This is my part of the NDM senior project: the eye-gaze dataset.

## 2. Dataset
- **Source:** Gaze4ASD (IEEE ICME 2025, [paper](https://ieeexplore.ieee.org/document/11210055)) → [github.com/yyzyyz001/Gaze4ASD](https://github.com/yyzyyz001/Gaze4ASD)
- **Size:** 166 children aged 3–7, each shown 30 social images for 3 seconds → 4,533 recordings (child × image) and 33,580 fixations
- **Features:** each fixation has an x position, a y position and a duration in ms, recorded with a 120 Hz Tobii eye tracker on a 2560 × 1440 screen
- **Balance:** 33 ASD children, 133 Typical children (about 20 % / 80 %)
- **Important detail:** each child appears in **up to 30 recordings**, so the data must be split by child, not by recording

## 3. Pipeline

| # | Step | What was done |
|---|------|---------------|
| 1 | Cleaning | Removed 992 off-screen fixations, 787 fixations shorter than 60 ms, and 49 recordings with too little looking time. Left: 31,738 fixations, 4,484 recordings, all 166 children |
| 2 | EDA | Compared 15 gaze measures between the groups, face-looking per image, group heat maps and fixation timing (`fig1`–`fig4`) |
| 3 | Features | 13 gaze features per recording (e.g. time on faces, time on eyes, gaze spread) + 3 **typicality scores**: how closely a child's gaze matches the average Typical and ASD heat maps |
| 4 | Split | **5-fold cross-validation by child**: each child is tested once per repeat, by a model that never saw them. Repeated 10 times for the classic models, 2 for the CNN and 3 for the GRU |
| 5 | Normalization | Z-score per image, then `StandardScaler` (Logistic Regression and SVM), fitted on the training children only |
| 6 | Models | **Logistic Regression**, **Random Forest** (500 trees), **SVM with RBF kernel** (C = 1), **CNN** on gaze heat maps, **GRU** on the gaze path |
| 7 | Evaluation | Accuracy, Precision, Recall, F1, AUC + confusion matrices |

### Why split by child?
Because every child has up to 30 recordings, a normal random split puts the same child in both train and test. The model can then "recognise" the child instead of learning ASD patterns, which gives fake high scores. Splitting by child keeps the test honest.

### The two deep models
- **CNN (images):** looks at the child's gaze heat map together with the picture they were shown, and learns *where* the child looked.
- **GRU (sequence):** reads the fixations one by one in order, and learns *how* the gaze moved.

Both give a score per image, and the child's final score is the average over their images.

## 4. EDA findings
- **Typical children look at faces more, on all 30 images.** The gap is largest on images 2, 4 and 8.
- ASD gaze is **more scattered**, with bigger jumps between fixations.
- **Fixation duration and number of fixations are not significantly different.** The difference is *where* children look, not how long each look lasts.
- The classes are imbalanced, so the classic models use balanced class weights and the deep models use a weighted loss.

| Measure (median per child) | ASD | Typical |
|---|---|---|
| Looking time on faces | 57 % | 71 % |
| Looking time on the eye region | 28 % | 47 % |
| Time before first look at a face | 93 ms | 36 ms |
| Gaze spread | 6.1° | 5.4° |
| Jump between fixations | 6.6° | 5.8° |

All five differences are statistically significant (Holm-corrected p < 0.01).

## 5. Results (166 children, each tested while unseen)

| Model | Input | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | Typicality scores | 0.811 | 0.516 | **0.785** | 0.623 | **0.870** |
| Logistic Regression | Gaze + typicality | 0.815 | 0.525 | 0.730 | 0.611 | 0.852 |
| Random Forest | Gaze + typicality | **0.869** | **0.713** | 0.570 | **0.633** | 0.825 |
| SVM (RBF) | Gaze + typicality | 0.824 | 0.649 | 0.255 | 0.363 | 0.802 |
| CNN | Heat map + picture | 0.744 | 0.427 | 0.712 | 0.528 | 0.850 |
| GRU | Gaze path | 0.743 | 0.424 | 0.727 | 0.533 | 0.844 |

Scores are averages over the repeats. The CNN and GRU AUC is averaged over the test folds, so compare it with the others only roughly.

**Why not judge by accuracy?** 80 % of the children are Typical, so a model that always answers "Typical" already gets 0.80 accuracy while catching no ASD child. Recall and AUC are the fairer measures here.

**Confusion matrix (best model, average of the 10 repeats, in children):**

|  | Predicted Typical | Predicted ASD |
|---|---|---|
| **True Typical** | 108.7 | 24.3 |
| **True ASD** | 7.1 | 25.9 |

**Best model for screening: Logistic Regression on the typicality scores.** It has the highest recall and AUC, catching about 78 % of ASD children (26 of 33). The cost is false alarms: about half of the children it flags are Typical. The deep models did not beat it, which is expected with only 33 ASD children.

## 6. Limitations
- **Few ASD children:** with only 33, one child changes recall by about 3 points.
- **No separate final test set:** the models were compared on the same cross-validation, so the best score may be slightly optimistic.
- **Possible attention effect:** ASD children also had less valid looking time and fewer usable images. These two measures were left out of the models above, but they may still affect the other features.
- **Images may not be special:** in a check on 114 children, the dataset's 30 control images separated the groups at least as well as the 30 selected ones (AUC 0.915 vs 0.876).
- **Lab eye tracker, not a phone:** the NDM app would use a phone camera, which is less precise, so these scores may not carry over directly.
- **Screening support only:** the result is not a diagnosis.

## 7. Files
| File | Purpose |
|---|---|
| `code/run_clean.py` | Cleaning + features per recording |
| `code/g4_data.py` | Shared functions: loading, cleaning rules, features, heat maps |
| `code/g4_eda.py` | EDA figures and group statistics |
| `code/g4_models.py` | Logistic Regression, Random Forest, SVM |
| `code/g4_deep.py` | CNN and GRU |
| `code/g4_control.py` | Selected images vs control images check |
| `code/face_boxes.json` | Face positions in the 30 images |
| `figures/fig1`–`fig4` (`.png`) | EDA plots |
| `results/cleaning_log.csv` | What each cleaning step removed |
| `results/eda_child_stats.csv` | Group comparison of the 15 gaze measures |
| `results/model_results_summary.csv` | Metrics for the classic models |
| `results/model_confusion_summed.csv` | Confusion matrices, summed over the 10 repeats |
| `results/deep_cnn_results.csv`, `results/deep_gru_results.csv` | Metrics for the CNN and GRU |

**Run (from inside the `code` folder):**
```
pip install numpy scipy pandas scikit-learn matplotlib pillow torch
git clone https://github.com/yyzyyz001/Gaze4ASD
mkdir out
python run_clean.py Gaze4ASD out
python g4_eda.py Gaze4ASD out
python g4_models.py Gaze4ASD out 10
python g4_deep.py Gaze4ASD out cnn 2
python g4_deep.py Gaze4ASD out gru 3
python g4_control.py Gaze4ASD out
```
