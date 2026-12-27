# NDM – Body-movement screening proof of concept (Defense II)

One feature, end to end: **recorded child session → body-movement model → report → doctor review → parent view.**
It is a screening indicator to support a specialist's review, **not a diagnosis**.

## Run
Windows shortcut: double-click `run_demo.bat` (starts the program and opens the page) or `run_tests.bat`.
Manual way:
```bash
pip install -r requirements.txt
python -m app.app                 # open http://127.0.0.1:5000
python -m pytest                  # 11 tests
```
Rebuild the model and the demo sessions from the dataset (optional):
```bash
python -m ml.body_movement.train_poc_model path/to/Final_dataset.xlsx
```

## Demo script (5 minutes)
1. Open the home page, enter a child code, choose `session_05.csv` (a child the model never saw), add a few parent notes → *Run screening*.
2. The doctor page shows the probability, the level and the parent's notes. The parent page still says "waiting for the doctor".
3. The doctor picks the final level, writes a note → *Confirm*. The parent page now shows the confirmed report.
4. Repeat with `session_03.csv` – the model misses this ASD child (shown honestly in the results).

## Other documents
- `RESULTS.md` – results, baseline, held-out check, speed, limitations (for the Evaluation & Results part)
- `docs/ARCHITECTURE.md` – how the POC maps to the Defense I design and what changed

## Note about library versions
The saved model was created with scikit-learn 1.9.1. If your version differs you will see an `InconsistentVersionWarning`; the tests still pass, but for a clean demo rebuild the model once with the command above (it needs `Final_dataset.xlsx`).

## Data source
Kinect gait dataset, Dryad `doi:10.5061/dryad.s7h44j150` (please cite the original authors). The demo sessions are rows of that dataset belonging to 12 children that were not used for training.

## Folder structure
- `ml/body_movement/` – `model.py` (load, validate, predict, report text), `train_poc_model.py`, `artifacts/` (model, 12 demo sessions, metrics)
- `app/` – Flask app (`app.py`), templates, JSON API (`/api/screen`, `/api/report/<id>`)
- `tests/` – model, validation, doctor-review flow, upload errors, response time

## What is real and what is not (limitations)
- **Real:** the body-movement model (logistic regression on 1259 Kinect features, 76 training children), validation of inputs, doctor confirmation before the parent sees anything, stored reports.
- **Held-out check:** 12 children never used for training: 11 of 12 classified correctly (recall 5/6 ASD, specificity 6/6), mean analysis time about 4 ms. Only 12 children: a demonstration, not a performance estimate. The main notebook reports repeated child-level cross-validation (about 0.86 accuracy per child).
- **Not yet:** camera capture (the 1259 features come from a Kinect with an undocumented extraction, so they cannot be computed from a phone video yet), the eye-gaze model, login/OTP, encryption at rest, the validated parent questionnaire (the form is a draft, not scored), the mobile app.
- Risk-level thresholds (0.40 / 0.65) are provisional; the data only has ASD vs Typical labels, so the "severe" band is not supported by data.
