# Nour Elsayed: Contribution to Defense II

## What I did in Defense II
- I was responsible for the proof of concept (POC), and I collaborated with Youssef Assi on it.
- I downloaded the dataset, uploaded it to the working environment, and prepared it (checking the columns, grouping the rows of each child, and cleaning missing values).
- I set up and ran the project from the terminal: installing the requirements, training the model, running the tests, and starting the web app. The terminal gives a local link, which I opened in the browser to try the demo myself.
- Body-movement feature, end to end: the model on the Dryad Kinect gait data (88 children) is Logistic Regression, compared with SVM, random forest and two simple baselines, evaluated per child with repeated 5-fold cross-validation.
- The Flask web demo: input validation, model score, risk level, a doctor confirmation page, and a parent page that shows only the confirmed report.
- 11 automated tests (`tests/`), the notebook (`NDM_Notebook_Final.ipynb`), `RESULTS.md` and `ARCHITECTURE.md` (which explains each change from the Defense I design).

## What is not done yet
- Eye-gaze model (data access is pending).
- Hand / video model (PAVIS data not checked yet).
- Parent video upload with a quality check, and re-test at low confidence.
- Tested only on Kinect gait data, not on phone video.
- The "Severe" risk level is not proven by the data.

## Tools used
- Python, scikit-learn, pandas, Flask, pytest, Google Colab / Jupyter, GitHub.
- Claude (AI assistant): used to write most of the code for the POC and the notebook, to design the evaluation, to write the documentation and to explain concepts. I ran and tested everything on my own laptop.

## Plan for Senior Project II (start months, not deadlines)
- Late January (after finals): update the POC after feedback; request the eye-gaze data; check PAVIS.
- February: eye-gaze model with child-level evaluation; video model.
- March to May: integrate models in the app; test on phone video against a doctor's diagnosis; tune fusion weights and risk levels.
- Last weeks before the thesis: fixes and writing only.
