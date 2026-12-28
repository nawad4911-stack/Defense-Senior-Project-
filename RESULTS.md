# Results (body-movement model)

All numbers below come from the main notebook (`NDM_Notebook.ipynb`) and from `ml/body_movement/artifacts/poc_metrics.json`.
Data: Dryad `doi:10.5061/dryad.s7h44j150` (Kinect gait data, 100 original children, 8 rows per child after augmentation; 88 distinct children after merging near-identical recordings).

## 1. Main estimate: repeated child-level cross-validation (5-fold x 3 repeats)
No child appears in both training and test. Metrics are computed **per child** (mean score of the child's rows).

- **Logistic regression**: accuracy 0.864, recall (ASD) 0.837, specificity 0.894, precision 0.901, AUC 0.94  (accuracy std over repeats 0.034)
- **Random forest**: accuracy 0.852, recall (ASD) 0.844, specificity 0.862, precision 0.875, AUC 0.926  (accuracy std over repeats 0.011)
- **SVM (RBF)**: accuracy 0.879, recall (ASD) 0.865, specificity 0.894, precision 0.904, AUC 0.954  (accuracy std over repeats 0.037)

**Simple baseline:** always predicting the larger class gives about 0.53 accuracy per child (47 ASD of 88 children) and 0 recall for the other class. The models are clearly above it.

Row-level numbers (less strict, rows of one child are not independent) are about 0.82 accuracy:

- **Logistic regression**: accuracy 0.823, recall (ASD) 0.833, specificity 0.813, precision 0.817, AUC 0.906  (accuracy std over repeats 0.017)
- **Random forest**: accuracy 0.819, recall (ASD) 0.852, specificity 0.787, precision 0.8, AUC 0.879  (accuracy std over repeats 0.013)
- **SVM (RBF)**: accuracy 0.823, recall (ASD) 0.843, specificity 0.803, precision 0.812, AUC 0.909  (accuracy std over repeats 0.013)

## 2. Held-out demonstration (the demo sessions)
12 children (6 ASD, 6 typical) were kept out of training; the model was trained on 76 children.
- accuracy 0.917, recall (ASD) 0.833 (5 of 6), specificity 1.0 (6 of 6)
- one ASD child is missed (`session_03.csv`, 22.1% -> Normal). Only 12 children: a demonstration, not a performance estimate.

## 3. Speed
- model analysis of one session: about 3.8 ms; whole screening request about 65-300 ms on a laptop (requirement NFR13: pages < 2 s, session analysis < 60 s).

## 4. Why child-level evaluation matters (diagnostic, do not quote as results)
Same logistic-regression model, row-level accuracy under different splits: naive 8-row blocks 0.88; merged children 0.82 (used above); stricter merge 0.81; random row split **0.96** (leaky: copies of the same child in train and test).

## 5. Test cases
`python -m pytest` runs 11 tests: model output, missing/empty/non-numeric input, risk levels, held-out sanity (at least 9 of 12 correct), response time, the doctor-review flow (the parent sees nothing before confirmation), CSV upload errors, API and path-traversal protection.

## 6. Limitations (stated honestly)
- Kinect (3D, lab) features; the 1259 features cannot yet be computed from a phone video (extraction is undocumented). The POC uses recorded feature files.
- The number of distinct children is inferred (about 88 of 100 blocks); the data has only ASD vs Typical labels, so the "severe" band and the 0.40 / 0.65 thresholds are provisional and not clinically validated.
- Small data (about 88 children); results come from one lab dataset and may not transfer to new settings.
- The eye-gaze and hand-movement models are not part of this POC (data access pending / not available).
- No login, encryption at rest, or validated parent questionnaire in the POC.

## 7. Improvement attempts (nested child-level cross-validation, per child)
- **Logistic regression (A5, fixed settings)**: accuracy 0.864 (std over repeats 0.034), recall ASD 0.837, specificity 0.894, AUC 0.94
- **SVM (RBF) (A5, fixed settings)**: accuracy 0.879 (std over repeats 0.037), recall ASD 0.865, specificity 0.894, AUC 0.954
- **Random forest (A5, fixed settings)**: accuracy 0.852 (std over repeats 0.011), recall ASD 0.844, specificity 0.862, AUC 0.926
- **LR, C tuned (nested)**: accuracy 0.875 (std over repeats 0.03), recall ASD 0.858, specificity 0.894, AUC 0.94
- **SVM, C and gamma tuned (nested)**: accuracy 0.871 (std over repeats 0.024), recall ASD 0.851, specificity 0.894, AUC 0.95
- **LR + best-100 features (nested)**: accuracy 0.826 (std over repeats 0.026), recall ASD 0.773, specificity 0.886, AUC 0.922
- **Soft vote LR + SVM + RF**: accuracy 0.875 (std over repeats 0.02), recall ASD 0.865, specificity 0.886, AUC 0.952

In our run no variant is clearly better than the simple fixed models: the differences are within the repeat-to-repeat spread (about 0.02-0.03). We keep logistic regression (probabilities, interpretable). One random 70/15/15 child split of the SVM gives test accuracy anywhere between 0.55 and 0.99 (median 0.85, about 14 test children), which is why we report repeated child-level cross-validation instead of a single split.
