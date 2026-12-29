# NDM — Defense II: Individual Contribution

**Student:** Youssef Shalaby  
**Student ID:** 202301920  
**University:** NewGiza University (NGU)  
**Project:** Neuro Divergence Management (NDM)  
**Milestone:** Defense II — December 2026  

## 1. Overview

During Defense II preparation, I contributed to the eye-gaze machine learning track, thesis documentation, and the proposed interactive quizzes and challenges component. My main technical objective was to establish baseline models that classify eye-gaze scanpaths as ASD or typically developing (TD), before the team investigates more advanced models and multimodal integration.

## 2. Technical contribution: eye-gaze analysis

### Data preparation and feature engineering

- Worked with the Saliency4ASD eye-tracking dataset, which contains 300 stimulus images.
- Processed scanpath text files containing fixation coordinates and duration, using the reset of the fixation index to identify individual scanpaths.
- Extracted 7,598 scanpaths: 3,761 ASD and 3,837 TD.
- Extracted 23 numerical features covering fixation timing, spatial distribution, saccades, scanpath length and entropy.
- Created training, validation and test partitions grouped by stimulus image to prevent the same image from appearing across partitions.

| Partition | Scanpaths | Stimulus images |
| --- | ---: | ---: |
| Training | 5,324 | 210 |
| Validation | 1,130 | 45 |
| Test | 1,144 | 45 |
| Total | 7,598 | 300 |

### Model development and evaluation

I trained and evaluated two traditional machine learning classifiers:

- **Random Forest:** baseline model with 300 trees and maximum depth of 12.
- **XGBoost:** second model trained with validation-based early stopping to compare performance with the Random Forest baseline.

During the initial XGBoost experiment, the model achieved an unrealistic 100% accuracy because the duplicate target column, `label`, was included among its inputs. I corrected the feature selection by excluding `label` and `subject_idx`, leaving the intended 23 features, and reran training and evaluation. I discarded the invalid initial results.

| Metric | Random Forest | XGBoost (corrected) |
| --- | ---: | ---: |
| Validation accuracy | 68.70% | 69.03% |
| Validation F1-score | 68.50% | 68.75% |
| Test accuracy | 70.00% | 70.72% |
| Test F1-score | 69.20% | 70.01% |

Corrected XGBoost test precision was 71.22%, recall was 68.84%, and the confusion matrix was:

| Actual / Predicted | TD | ASD |
| --- | ---: | ---: |
| TD | 418 | 158 |
| ASD | 177 | 391 |

The most important XGBoost features were total fixation duration, minimum fixation duration and number of fixations. XGBoost showed a small numerical improvement over Random Forest, not a proven statistically significant improvement.

These are preliminary **scanpath-level** results from Saliency4ASD. Image-grouped splitting does not establish participant independence. The Random Forest input-feature consistency and participant overlap should be checked before drawing conclusions about unseen children. These experiments are separate from the team's Gaze4ASD dataset analysis documented in the thesis.

### Technical deliverables

- `src/extract_features.py` — scanpath feature extraction.
- `src/split_data.py` — image-grouped partitioning.
- `src/baseline_rf.py` — Random Forest baseline.
- `src/model_xgboost.py` — XGBoost training and evaluation.
- `reports/xgboost/` — model, metrics, predictions, feature importance and model comparison outputs.

## 3. Thesis and research contribution

I worked on Chapter 1 (Introduction), covering all seven required sections: background and motivation, problem statement, objectives, scope and limitations, proposed solution overview, project plan and timeline, and thesis organization.

- Prepared and revised the chapter according to the NGU thesis template.
- Included the project Gantt chart, risk mitigation table and IEEE-style references.
- Removed detailed experimental and methodology information from the introduction to avoid overlapping with the other chapters.
- Shared the introduction and research references with my teammates to support their literature review and maintain consistent citation numbering.
- Prepared a research comparison and research-gap outline to assist the literature review.
- Updated the abstract and Section 1.7 in the combined thesis to reflect the overall project and its chapter structure.

Relevant documents: `NDM_Chapter_1_Introduction_Revised.docx` and `NDM_Thesis_Updated.docx`.

## 4. Interactive quizzes and challenges

My assigned application component concerns child-friendly quizzes, challenges and engagement. I prepared the explanation of this feature for the project video.

The proposed component includes age-appropriate activities such as picture matching, memory games, visual search and simple puzzles. It is intended to record response time, accuracy and completion rate, allowing parents and healthcare professionals to review engagement and progress. Adjustable sounds, animations and pause/stop controls are intended to respect individual sensory preferences.

These activities are supportive and are not diagnostic tests. This section describes the proposed design and presentation preparation; a completed implementation, integration or user testing is not claimed here.

## 5. Remaining work and limitations

- Complete or verify EDA and the planned normalized SVM baseline and grouped cross-validation.
- Investigate participant-independent evaluation and confirm baseline feature consistency.
- Coordinate with the teammates working on fixation-map/image models and body movement.
- Investigate multimodal fusion only with a suitable validation protocol and appropriately matched data.
- Implement, integrate and test the interactive activities as planned.

## 6. AI assistance

I used ChatGPT for technical guidance, code drafting and debugging, result interpretation, thesis drafting and editing, and preparation of the video script. I ran the model scripts locally and supplied the actual terminal results. Details of AI assistance are recorded separately in the AI-use log.
