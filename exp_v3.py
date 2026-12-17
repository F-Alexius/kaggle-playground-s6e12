"""Kaggle S6E12 v3 ablation: single-variable test of colsample_bytree=0.7 on top of v2."""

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

V2_MEAN_CV = 0.834995
V2_OOF_AUC = 0.834984


def main() -> None:
    """Run v3 single-variable ablation (colsample_bytree=0.7) and compare against v2."""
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

    for col in CAT_COLS:
        cat_dtype = pd.CategoricalDtype(categories=sorted(X[col].unique()))
        X[col] = X[col].astype(cat_dtype)
        X_test[col] = X_test[col].astype(cat_dtype)

    print("=== 1. Data Shapes Check (v3, 27 features) ===")
    print(f"X.shape:      {X.shape}")
    print(f"y.shape:      {y.shape}")
    print(f"X_test.shape: {X_test.shape}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=45)
    oof_preds = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs: list[float] = []
    best_iters: list[int] = []

    print("\n=== 2. 5-Fold Stratified CV (seed=45, colsample_bytree=0.7) ===")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Single-variable change on top of v2: colsample_bytree=0.7.
        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            colsample_bytree=0.7,
            random_state=45,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        best_iter = int(model.best_iteration_)
        best_iters.append(best_iter)

        val_probs = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_probs
        fold_auc = roc_auc_score(y_val, val_probs)
        fold_aucs.append(fold_auc)

        test_preds += model.predict_proba(X_test)[:, 1] / 5

        print(
            f"Fold {fold}: val_rows={len(val_idx)} | "
            f"val_pos_rate={y_val.mean():.6f} | best_iter={best_iter} | "
            f"v3 AUC={fold_auc:.6f}"
        )

    mean_cv_auc = float(np.mean(fold_aucs))
    oof_auc = float(roc_auc_score(y, oof_preds))
    mean_delta = mean_cv_auc - V2_MEAN_CV
    oof_delta = oof_auc - V2_OOF_AUC
    elapsed = time.perf_counter() - start_time

    print("\n=== 3. Ablation Summary vs v2 ===")
    print(f"v2 Mean CV ROC AUC: {V2_MEAN_CV:.6f}")
    print(f"v3 Mean CV ROC AUC: {mean_cv_auc:.6f} ({mean_delta:+.6f})")
    print(f"v2 Overall OOF AUC: {V2_OOF_AUC:.6f}")
    print(f"v3 Overall OOF AUC: {oof_auc:.6f} ({oof_delta:+.6f})")
    print(f"Best iterations:    {best_iters}")
    print(f"Total runtime:      {elapsed:.2f}s")

    print("\n=== 4. Submission Output ===")
    if mean_cv_auc > V2_MEAN_CV:
        sub_path = sub_dir / "sub_v3.csv"
        sub = pd.DataFrame({"id": test_id, "attrition": test_preds})
        sub.to_csv(sub_path, index=False)
        print(f"Beat v2! Saved path: {sub_path}")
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
    else:
        print("Did not beat v2 Mean CV; skipped saving sub_v3.csv.")


if __name__ == "__main__":
    main()
