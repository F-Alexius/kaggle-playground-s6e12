"""Kaggle S6E12 v0 baseline: Stratified 5-Fold LightGBM classifier."""

from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
]


def main() -> None:
    """Run 5-fold stratified LightGBM baseline and save sub_v0.csv."""
    start_time = time.perf_counter()

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    sub_dir = base_dir / "submissions"
    sub_dir.mkdir(exist_ok=True)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    y = train["attrition"].map({"No": 0, "Yes": 1})
    if y.isnull().any():
        raise ValueError("Unexpected values found in target column 'attrition'.")

    test_id = test["id"].copy()
    X = train.drop(columns=["id", "attrition"])
    X_test = test.drop(columns=["id"])

    # Fit category vocabularies strictly on training data before CV/test inference.
    for col in CAT_COLS:
        cat_dtype = pd.CategoricalDtype(categories=sorted(X[col].unique()))
        X[col] = X[col].astype(cat_dtype)
        X_test[col] = X_test[col].astype(cat_dtype)

    print("=== 1. Data Shapes & Target Check ===")
    print(f"X.shape: {X.shape}")
    print(f"y.shape: {y.shape}")
    print(f"X_test.shape: {X_test.shape}")
    print(f"y positive rate ('Yes'=1): {y.mean():.6f}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=45)
    oof_preds = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs: list[float] = []

    print("\n=== 2. 5-Fold Stratified CV (seed=45) ===")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(random_state=45, n_jobs=-1, verbosity=-1)
        model.fit(X_train, y_train)

        val_probs = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_probs
        fold_auc = roc_auc_score(y_val, val_probs)
        fold_aucs.append(fold_auc)

        test_preds += model.predict_proba(X_test)[:, 1] / 5

        print(
            f"Fold {fold}: val_rows={len(val_idx)} | "
            f"val_pos_rate={y_val.mean():.6f} | ROC AUC={fold_auc:.6f}"
        )

    mean_cv_auc = float(np.mean(fold_aucs))
    oof_auc = float(roc_auc_score(y, oof_preds))
    elapsed = time.perf_counter() - start_time

    print(f"\n5-Fold Mean CV ROC AUC: {mean_cv_auc:.6f}")
    print(f"Overall OOF ROC AUC:    {oof_auc:.6f}")
    print(f"Total runtime:          {elapsed:.2f}s")

    sub_path = sub_dir / "sub_v0.csv"
    sub = pd.DataFrame({"id": test_id, "attrition": test_preds})
    sub.to_csv(sub_path, index=False)

    print("\n=== 3. Submission Verification ===")
    print(f"Saved path: {sub_path}")
    print(f"sub.shape:  {sub.shape}")
    print(f"columns:    {list(sub.columns)}")
    print(f"nulls:      {sub.isnull().sum().to_dict()}")
    print(f"id aligned: {bool((sub['id'] == test['id']).all())}")
    print(
        f"attrition min/mean/max: "
        f"{sub['attrition'].min():.6f} / "
        f"{sub['attrition'].mean():.6f} / "
        f"{sub['attrition'].max():.6f}"
    )
    print("\nsub.head(5):")
    print(sub.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
