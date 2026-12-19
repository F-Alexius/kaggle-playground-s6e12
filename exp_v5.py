"""Kaggle S6E12 v5 ablation: single-variable test of min_child_samples=200 on top of v4."""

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

V4_FOLD_AUCS = [0.836747, 0.833989, 0.835766, 0.835008, 0.835004]
V4_MEAN_CV = 0.835303
V4_OOF_AUC = 0.835292


def main() -> None:
    """Run v5 single-variable ablation (min_child_samples=200) and compare against v4."""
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

    print("=== 1. Data Shapes & Nulls Check (v5, 27 features) ===")
    print(f"X.shape:      {X.shape} | X nulls == 0: {bool(X.isnull().sum().sum() == 0)}")
    print(f"y.shape:      {y.shape} | y nulls == 0: {bool(y.isnull().sum() == 0)}")
    print(f"X_test.shape: {X_test.shape} | X_test nulls == 0: {bool(X_test.isnull().sum().sum() == 0)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=45)
    oof_preds = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs: list[float] = []
    best_iters: list[int] = []
    fold_wins = 0

    print(
        "\n=== 2. 5-Fold Stratified CV (seed=45, colsample_bytree=0.7, "
        "subsample=0.75, subsample_freq=1, min_child_samples=200) ==="
    )
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Single-variable change on top of v4: min_child_samples=200 (default 20).
        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            colsample_bytree=0.7,
            subsample=0.75,
            subsample_freq=1,
            min_child_samples=200,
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

        v4_fold = V4_FOLD_AUCS[fold - 1]
        fold_delta = fold_auc - v4_fold
        if fold_auc > v4_fold:
            fold_wins += 1

        test_preds += model.predict_proba(X_test)[:, 1] / 5

        print(
            f"Fold {fold}: val_rows={len(val_idx)} | "
            f"val_pos_rate={y_val.mean():.6f} | best_iter={best_iter} | "
            f"v5 AUC={fold_auc:.6f} (vs v4: {fold_delta:+.6f})"
        )

    mean_cv_auc = float(np.mean(fold_aucs))
    oof_auc = float(roc_auc_score(y, oof_preds))
    mean_delta = mean_cv_auc - V4_MEAN_CV
    oof_delta = oof_auc - V4_OOF_AUC
    elapsed = time.perf_counter() - start_time

    print("\n=== 3. Ablation Summary vs v4 ===")
    print(f"v4 Mean CV ROC AUC: {V4_MEAN_CV:.6f}")
    print(f"v5 Mean CV ROC AUC: {mean_cv_auc:.6f} ({mean_delta:+.6f}, {fold_wins}/5 folds won)")
    print(f"v4 Overall OOF AUC: {V4_OOF_AUC:.6f}")
    print(f"v5 Overall OOF AUC: {oof_auc:.6f} ({oof_delta:+.6f})")
    print(f"Best iterations:    {best_iters}")
    print(f"Total runtime:      {elapsed:.2f}s")

    print("\n=== 4. Submission Output ===")
    if mean_cv_auc > V4_MEAN_CV:
        sub_path = sub_dir / "sub_v5.csv"
        sub = pd.DataFrame({"id": test_id, "attrition": test_preds})
        sub.to_csv(sub_path, index=False)
        print(f"Beat v4! Saved path: {sub_path}")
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
        print("Did not beat v4 Mean CV; skipped saving sub_v5.csv.")


if __name__ == "__main__":
    main()
