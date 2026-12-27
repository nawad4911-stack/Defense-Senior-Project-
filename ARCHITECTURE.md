# Architecture of the proof of concept and how it maps to the Defense I design

Source of the design: the project thesis, Chapter 4, Figure 4.2 (layered architecture) and Section 4.2.5 (medical report and doctor review).

```
 recorded session (features file)             Presentation layer (web pages, POC)
            |                                   app/templates/*.html
            v
   input validation  ------------------>  Application layer (API)
   (columns, empty, missing values)        app/app.py  -> /session, /doctor, /parent, /api/*
            |
            v
   body-movement model (AI layer)          ml/body_movement/model.py
   probability of ASD-related indicators   (median imputation -> scaling -> logistic regression)
            |
            v
   report generator (status: pending)      ml/body_movement/model.py (risk level, plain summary)
            |
            v
   doctor confirms or corrects  ---------> parent sees the confirmed report only
            |
            v
   stored report (SQLite, local file)      Data layer (POC: SQLite instead of the encrypted relational database)
```

## What matches the Defense I design
- Layered structure: presentation, application (API), AI, data.
- The AI report is created as **pending** and is shown to the parent **only after the doctor confirms or corrects it** (thesis 4.2.5, FR2).
- The report contains the detection score, the category and a plain-language summary, and states that it is not a diagnosis.
- Risk bands use the provisional thresholds of the design (below 0.40 Normal, 0.40 to 0.65 Autism indicators, above 0.65 Severe indicators).
- Score fusion is designed to take several models; the notebook already contains the fusion function (Part C) so the eye-gaze and hand models can be added.

## Changes from the design, and why
| Design (Defense I) | Proof of concept | Reason |
|---|---|---|
| One mobile app with four role interfaces | Simple web pages for the parent form, the doctor page and the parent page | The POC focuses on the core ML feature; the mobile app is planned for Senior Project II |
| On-device camera capture and pre-processing | A recorded feature file is the input | The 1259 Kinect features cannot yet be computed from a phone video (extraction is undocumented) |
| Three models fused (eye, hand, body) | Body-movement model only | Eye-gaze data access is pending; no hand-movement data yet |
| Model types in the Defense I deck and report: LSTM (eye gaze), CNN (hand), VGG16 (body), trained on the Figshare eye-tracking table and the PAVIS IIT video data | Logistic Regression on 1259 tabular Kinect gait features (Dryad dataset, 88 children after grouping) | The Figshare file is a demographic table without gaze recordings; the PAVIS video data was not downloaded or checked; the Kinect feature table was available and allows a leak-free child-level evaluation. Deep models (LSTM/CNN/VGG16) remain planned for Senior Project II once the eye and video data are available |
| Password + one-time-code login, AES-256 / TLS 1.3, audit log | None | Out of scope for the POC; planned for Senior Project II |
| Encrypted relational database (13 entities) | Local SQLite file with one table | POC only |
| Chatbot with validated questionnaires | Free-text parent notes (draft, not scored) | The validated questionnaire is chosen with the clinical consultants |
