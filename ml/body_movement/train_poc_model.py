"""Train the POC body-movement model and prepare reproducible demo sessions.

Usage:  python -m ml.body_movement.train_poc_model path/to/Final_dataset.xlsx

What it does (same protocol as the main notebook):
  1. infer one ID per child (8 consecutive rows = one child; near-identical blocks are merged)
  2. hold out 12 children (6 ASD + 6 Typical) that the model NEVER sees during training
  3. fit the Pipeline (median imputation -> constant-column removal -> scaling -> logistic regression)
  4. evaluate on the held-out children (per child) and save: model, metrics, demo session CSVs (no labels inside)
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, roc_auc_score, confusion_matrix

SEED, ROWS_PER_CHILD, MERGE_THR, N_HOLDOUT_PER_CLASS = 42, 8, 4.0, 6
ART = Path(__file__).parent / "artifacts"


def infer_children(X, y):
    block = np.arange(len(X)) // ROWS_PER_CHILD
    nb = block.max() + 1
    assert all(len(set(y[block == b])) == 1 for b in range(nb)), "an 8-row block mixes labels"
    Z = StandardScaler().fit_transform(X.fillna(X.median()).loc[:, X.nunique() > 1])
    means = np.array([Z[block == b].mean(0) for b in range(nb)])
    D = cdist(means, means); np.fill_diagonal(D, np.inf)
    return connected_components(D < MERGE_THR)[1][block]


def make_model():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("vt", VarianceThreshold(0.0)), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(C=0.01, max_iter=5000))])


def main(xlsx):
    raw = pd.read_excel(xlsx)
    y = (raw["class"].astype(str).str.strip().str.upper() == "A").astype(int).values
    X = raw.drop(columns="class").apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    groups = infer_children(X, y)
    child_y = pd.Series(y).groupby(groups).first()

    rng = np.random.RandomState(7)
    hold = list(rng.choice(child_y[child_y == 1].index, N_HOLDOUT_PER_CLASS, replace=False)) + \
           list(rng.choice(child_y[child_y == 0].index, N_HOLDOUT_PER_CLASS, replace=False))
    is_hold = np.isin(groups, hold)
    model = make_model().fit(X[~is_hold], y[~is_hold])

    # ---- evaluate on held-out children (per child) ----
    p_rows = model.predict_proba(X[is_hold])[:, 1]
    g = pd.DataFrame({"p": p_rows, "g": groups[is_hold], "y": y[is_hold]}).groupby("g").agg(p=("p", "mean"), y=("y", "first"))
    pred = (g.p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(g.y, pred, labels=[0, 1]).ravel()
    metrics = {"n_train_children": int(len(child_y) - len(hold)), "n_heldout_children": len(hold),
               "heldout_child_level": {"accuracy": round(accuracy_score(g.y, pred), 3), "recall_ASD": round(recall_score(g.y, pred), 3),
                                       "specificity": round(tn / (tn + fp), 3), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
               "note": "Only 12 held-out children: a demonstration, not a performance estimate. See the notebook for the repeated "
                       "child-level cross-validation (about 0.86 accuracy per child)."}
    # latency of one screening call
    t0 = time.perf_counter()
    for k in hold: model.predict_proba(X[groups == k])
    metrics["mean_latency_ms_per_session"] = round((time.perf_counter() - t0) / len(hold) * 1000, 1)

    # ---- demo sessions (features only; ground truth kept in a separate manifest) ----
    order = list(rng.permutation(hold))
    manifest = {}
    for i, k in enumerate(order, 1):
        name = f"session_{i:02d}.csv"
        X[groups == k].to_csv(ART / "demo_sessions" / name, index=False)
        manifest[name] = {"true_label": "ASD" if child_y[k] else "Typical", "model_p_asd": round(float(g.loc[k, "p"]), 3)}
    joblib.dump({"model": model, "features": list(X.columns), "seed": SEED, "merge_threshold": MERGE_THR}, ART / "body_poc_model.joblib")
    (ART / "demo_manifest.json").write_text(json.dumps(manifest, indent=2))
    (ART / "poc_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2)); print("demo sessions:", len(manifest))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Final_dataset.xlsx")
