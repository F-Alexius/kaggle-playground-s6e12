"""Kaggle S6E12 v1 ablation: add burnout_minus_engagement on top of v0."""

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

V0_FOLD_AUCS = [0.836116, 0.833360, 0.835259, 0.834295, 0.834363]
V0_MEAN_CV = 0.834679


def main() -> None:
    """Run v1 single-variable ablation and compare against v0."""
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

    # Single-variable change for v1: row-wise net burnout minus engagement.
    X["burnout_minus_engagement"] = X["burnout_score"] - X["engagement_score"]
    X_test["burnout_minus_engagement"] = (
        X_test["burnout_score"] - X_test["engagement_score"]
    )

    for col in CAT_COLS:
        cat_dtype = pd.CategoricalDtype(categories=sorted(X[col].unique()))
        X[col] = X[col].astype(cat_dtype)
        X_test[col] = X_test[col].astype(cat_dtype)

    print("=== 1. Data Shapes Check (v1) ===")
    print(f"X.shape:      {X.shape}")
    print(f"y.shape:      {y.shape}")
    print(f"X_test.shape: {X_test.shape}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=45)
    oof_preds = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs: list[float] = []
    fold1_gain_df: pd.DataFrame | None = None

    print("\n=== 2. 5-Fold Stratified CV (seed=45) vs v0 ===")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(random_state=45, n_jobs=-1, verbosity=-1)
        model.fit(X_train, y_train)

        if fold == 1:
            fold1_gain_df = (
                pd.DataFrame(
                    {
                        "feat": X.columns,
                        "gain": model.booster_.feature_importance("gain"),
                        "split": model.booster_.feature_importance("split"),
                    }
                )
                .sort_values("gain", ascending=False)
                .reset_index(drop=True)
            )
            fold1_gain_df["rank"] = fold1_gain_df.index + 1

        val_probs = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_probs
        fold_auc = roc_auc_score(y_val, val_probs)
        fold_aucs.append(fold_auc)

        test_preds += model.predict_proba(X_test)[:, 1] / 5

        v0_auc = V0_FOLD_AUCS[fold - 1]
        delta = fold_auc - v0_auc
        print(
            f"Fold {fold}: val_rows={len(val_idx)} | "
            f"val_pos_rate={y_val.mean():.6f} | "
            f"v1 AUC={fold_auc:.6f} | v0 AUC={v0_auc:.6f} | delta={delta:+.6f}"
        )

    mean_cv_auc = float(np.mean(fold_aucs))
    oof_auc = float(roc_auc_score(y, oof_preds))
    mean_delta = mean_cv_auc - V0_MEAN_CV
    improved_folds = sum(
        v1_a > v0_a for v1_a, v0_a in zip(fold_aucs, V0_FOLD_AUCS)
    )
    elapsed = time.perf_counter() - start_time

    print("\n=== 3. Ablation Summary ===")
    print(f"v0 Mean CV ROC AUC: {V0_MEAN_CV:.6f}")
    print(f"v1 Mean CV ROC AUC: {mean_cv_auc:.6f} ({mean_delta:+.6f})")
    print(f"v1 Overall OOF AUC: {oof_auc:.6f}")
    print(f"Improved folds:     {improved_folds} / 5")
    print(f"Total runtime:      {elapsed:.2f}s")

    if fold1_gain_df is not None:
        new_feat_row = fold1_gain_df[
            fold1_gain_df["feat"] == "burnout_minus_engagement"
        ].iloc[0]
        print(
            f"\nFold 1 new feature rank: #{int(new_feat_row['rank'])} | "
            f"gain={new_feat_row['gain']:.2f} | split={int(new_feat_row['split'])}"
        )
        print("Fold 1 Top 5 features by gain:")
        print(
            fold1_gain_df.head(5)[["rank", "feat", "gain", "split"]].to_string(
                index=False
            )
        )

    print("\n=== 4. Submission Output ===")
    if mean_cv_auc > V0_MEAN_CV:
        sub_path = sub_dir / "sub_v1.csv"
        sub = pd.DataFrame({"id": test_id, "attrition": test_preds})
        sub.to_csv(sub_path, index=False)
        print(f"Beat v0! Saved path: {sub_path}")
        print(f"sub.shape:  {sub.shape}")
        print(f"columns:    {list(sub.columns)}")
        print(f"nulls:      {sub.isnull().sum().to_dict()}")
        print(
            f"attrition min/mean/max: "
            f"{sub['attrition'].min():.6f} / "
            f"{sub['attrition'].mean():.6f} / "
            f"{sub['attrition'].max():.6f}"
        )
    else:
        print("Did not beat v0 Mean CV; skipped saving sub_v1.csv.")


if __name__ == "__main__":
    main()
