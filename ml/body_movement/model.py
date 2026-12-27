"""Body-movement screening model: loading, validation, prediction and report text.

The model is a screening indicator for doctor review. It is NOT a diagnosis.
Risk-level thresholds are PROVISIONAL (from the design document) and are not clinically validated:
the training data only has ASD vs Typical labels, so the "severe" band is not supported by data.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ARTIFACTS = Path(__file__).parent / "artifacts"
NORMAL_MAX, SEVERE_MIN = 0.40, 0.65          # provisional
MAX_MISSING_FRACTION = 0.20                  # reject files with more than 20% missing feature values
DISCLAIMER = ("This is a screening indicator to support a specialist's review. It is not a diagnosis "
              "and must not replace clinical assessment.")


class InputError(ValueError):
    """The uploaded recording cannot be used (wrong columns, empty, too many missing values)."""


def load_bundle(path=None):
    return joblib.load(path or ARTIFACTS / "body_poc_model.joblib")


def risk_level(p):
    return "Normal" if p < NORMAL_MAX else ("Autism indicators" if p <= SEVERE_MIN else "Severe indicators")


def validate(df, features):
    if df is None or len(df) == 0:
        raise InputError("The file has no rows.")
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise InputError(f"The file is missing {len(missing)} of the {len(features)} required feature columns "
                         f"(e.g. {', '.join(missing[:3])}).")
    X = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if X.isna().to_numpy().mean() > MAX_MISSING_FRACTION:
        raise InputError("Too many missing or non-numeric values in the feature columns.")
    return X


def screen_child(df, bundle):
    """df: the feature rows of ONE child recording (one or more rows, same columns as the training data)."""
    X = validate(df, bundle["features"])
    p = float(bundle["model"].predict_proba(X)[:, 1].mean())
    return {"model": "body_movement", "p_asd": round(p, 3), "risk_level": risk_level(p), "n_rows_used": int(len(X))}


SUMMARY = {
    "Normal": "The body-movement analysis did not show a pattern that resembles the autism-related examples the model learned from.",
    "Autism indicators": "The body-movement analysis showed a pattern that partly resembles the autism-related examples the model learned from.",
    "Severe indicators": "The body-movement analysis showed a pattern that strongly resembles the autism-related examples the model learned from.",
}


def plain_summary(level):
    return SUMMARY[level] + " " + DISCLAIMER + " Please discuss the result with a specialist doctor."
