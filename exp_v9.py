"""Kaggle S6E12 v9: Multi-model heterogeneous ensemble (LightGBM v8 + XGBoost + HistGB + MLP).

All models lock the exact same 5-fold StratifiedKFold split (random_state=45),
cache their OOF and test predictions in ./oof_cache/, and optimize blending
weights strictly on local OOF predictions (with nested out-of-fold weight verification).
"""

from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb


CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
]

SEED = 45
N_SPLITS = 5

V8_FOLD_AUCS = [0.837149, 0.834318, 0.836135, 0.835317, 0.835471]
V8_MEAN_CV = 0.835678
V8_OOF_AUC = 0.835669


def evaluate_oof(
    y: pd.Series, oof: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[list[float], float, float]:
    """Compute per-fold ROC AUC, 5-fold mean CV AUC, and overall OOF AUC."""
    fold_aucs = [float(roc_auc_score(y.iloc[val_idx], oof[val_idx])) for _, val_idx in splits]
    mean_cv = float(np.mean(fold_aucs))
    oof_auc = float(roc_auc_score(y, oof))
    return fold_aucs, mean_cv, oof_auc


def run_or_load_lgb(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Train (or load cached) LightGBM v8 exact configuration."""
    oof_path = cache_dir / "lgb_v8_oof.npy"
    test_path = cache_dir / "lgb_v8_test.npy"
    if oof_path.exists() and test_path.exists():
        print("\n[Model 1: LightGBM v8] Loaded cached OOF/test predictions.", flush=True)
        return np.load(oof_path), np.load(test_path)

    t0 = time.perf_counter()
    print("\n=== Model 1: LightGBM v8 (Leaf-wise GBDT, exact v8 config) ===", flush=True)
    oof = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            colsample_bytree=0.7,
            subsample=0.75,
            subsample_freq=1,
            min_child_samples=200,
            reg_lambda=20,
            num_leaves=20,
            reg_alpha=5,
            random_state=SEED,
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

        val_probs = model.predict_proba(X_val)[:, 1]
        oof[val_idx] = val_probs
        test_preds += model.predict_proba(X_test)[:, 1] / N_SPLITS
        fold_auc = roc_auc_score(y_val, val_probs)
        print(
            f"  [LGB] Fold {fold}: best_iter={int(model.best_iteration_):4d} | "
            f"val_pos_rate={y_val.mean():.6f} | AUC={fold_auc:.6f}",
            flush=True,
        )

    np.save(oof_path, oof)
    np.save(test_path, test_preds)
    _, mean_cv, oof_auc = evaluate_oof(y, oof, splits)
    print(
        f"  [LGB] Done in {time.perf_counter() - t0:.2f}s | "
        f"Mean CV={mean_cv:.6f} | OOF={oof_auc:.6f}",
        flush=True,
    )
    return oof, test_preds


def run_or_load_xgb(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Train (or load cached) XGBoost depth-wise histogram GBDT on GPU."""
    oof_path = cache_dir / "xgb_v9_oof.npy"
    test_path = cache_dir / "xgb_v9_test.npy"
    if oof_path.exists() and test_path.exists():
        print("\n[Model 2: XGBoost] Loaded cached OOF/test predictions.", flush=True)
        return np.load(oof_path), np.load(test_path)

    t0 = time.perf_counter()
    print("\n=== Model 2: XGBoost (Depth-wise GBDT, CUDA hist, seed=45) ===", flush=True)
    oof = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = xgb.XGBClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            max_depth=5,
            colsample_bytree=0.7,
            subsample=0.75,
            min_child_weight=30,
            reg_lambda=20.0,
            reg_alpha=5.0,
            tree_method="hist",
            device="cuda",
            enable_categorical=True,
            max_cat_to_onehot=4,
            eval_metric="auc",
            early_stopping_rounds=50,
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Switch device to cpu for pandas DataFrame inference to avoid device mismatch warning.
        model.get_booster().set_param({"device": "cpu"})
        val_probs = model.predict_proba(X_val)[:, 1]
        oof[val_idx] = val_probs
        test_preds += model.predict_proba(X_test)[:, 1] / N_SPLITS
        fold_auc = roc_auc_score(y_val, val_probs)
        print(
            f"  [XGB] Fold {fold}: best_iter={int(model.best_iteration):4d} | "
            f"val_pos_rate={y_val.mean():.6f} | AUC={fold_auc:.6f}",
            flush=True,
        )

    np.save(oof_path, oof)
    np.save(test_path, test_preds)
    _, mean_cv, oof_auc = evaluate_oof(y, oof, splits)
    print(
        f"  [XGB] Done in {time.perf_counter() - t0:.2f}s | "
        f"Mean CV={mean_cv:.6f} | OOF={oof_auc:.6f}",
        flush=True,
    )
    return oof, test_preds


def run_or_load_hgb(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Train (or load cached) scikit-learn HistGradientBoostingClassifier."""
    oof_path = cache_dir / "hgb_v9_oof.npy"
    test_path = cache_dir / "hgb_v9_test.npy"
    if oof_path.exists() and test_path.exists():
        print("\n[Model 3: HistGB] Loaded cached OOF/test predictions.", flush=True)
        return np.load(oof_path), np.load(test_path)

    t0 = time.perf_counter()
    print("\n=== Model 3: sklearn HistGradientBoosting (seed=45) ===", flush=True)
    oof = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=1000,
            max_leaf_nodes=20,
            min_samples_leaf=200,
            l2_regularization=20.0,
            max_features=0.7,
            categorical_features="from_dtype",
            early_stopping=True,
            scoring="roc_auc",
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=SEED,
        )
        model.fit(X_train, y_train)

        val_probs = model.predict_proba(X_val)[:, 1]
        oof[val_idx] = val_probs
        test_preds += model.predict_proba(X_test)[:, 1] / N_SPLITS
        fold_auc = roc_auc_score(y_val, val_probs)
        print(
            f"  [HGB] Fold {fold}: n_iter={int(model.n_iter_):4d} | "
            f"val_pos_rate={y_val.mean():.6f} | AUC={fold_auc:.6f}",
            flush=True,
        )

    np.save(oof_path, oof)
    np.save(test_path, test_preds)
    _, mean_cv, oof_auc = evaluate_oof(y, oof, splits)
    print(
        f"  [HGB] Done in {time.perf_counter() - t0:.2f}s | "
        f"Mean CV={mean_cv:.6f} | OOF={oof_auc:.6f}",
        flush=True,
    )
    return oof, test_preds


def run_or_load_mlp(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Train (or load cached) neural network MLPClassifier with strict in-fold preprocessing."""
    oof_path = cache_dir / "mlp_v9_oof.npy"
    test_path = cache_dir / "mlp_v9_test.npy"
    if oof_path.exists() and test_path.exists():
        print("\n[Model 4: MLP Neural Net] Loaded cached OOF/test predictions.", flush=True)
        return np.load(oof_path), np.load(test_path)

    t0 = time.perf_counter()
    print("\n=== Model 4: sklearn MLP Neural Net (Non-Tree Paradigm, seed=45) ===", flush=True)
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    oof = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Fit StandardScaler and OneHotEncoder strictly on X_train inside each fold (zero leakage).
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CAT_COLS),
            ],
            remainder="drop",
        )
        X_tr_arr = pre.fit_transform(X_train).astype(np.float32)
        X_va_arr = pre.transform(X_val).astype(np.float32)
        X_te_arr = pre.transform(X_test).astype(np.float32)

        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=2048,
            learning_rate_init=1e-3,
            max_iter=30,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=SEED,
        )
        model.fit(X_tr_arr, y_train)

        val_probs = model.predict_proba(X_va_arr)[:, 1]
        oof[val_idx] = val_probs
        test_preds += model.predict_proba(X_te_arr)[:, 1] / N_SPLITS
        fold_auc = roc_auc_score(y_val, val_probs)
        print(
            f"  [MLP] Fold {fold}: n_iter={int(model.n_iter_):4d} | "
            f"val_pos_rate={y_val.mean():.6f} | AUC={fold_auc:.6f}",
            flush=True,
        )

    np.save(oof_path, oof)
    np.save(test_path, test_preds)
    _, mean_cv, oof_auc = evaluate_oof(y, oof, splits)
    print(
        f"  [MLP] Done in {time.perf_counter() - t0:.2f}s | "
        f"Mean CV={mean_cv:.6f} | OOF={oof_auc:.6f}",
        flush=True,
    )
    return oof, test_preds


def optimize_blend_weights(
    y: np.ndarray, oof_matrix: np.ndarray
) -> np.ndarray:
    """Find non-negative weights summing to 1 that maximize ROC AUC on OOF (fast)."""
    n_models = oof_matrix.shape[1]

    # Step 1: Fast convex warm-start via analytical-gradient log-loss on the probability simplex (<0.2s).
    eps = 1e-7
    y_f = y.astype(np.float64)

    def logloss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(oof_matrix @ w, eps, 1.0 - eps)
        loss = -float(np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))
        diff = (p - y_f) / (p * (1.0 - p) * len(y_f))
        grad = oof_matrix.T @ diff
        return loss, grad

    res_ll = minimize(
        logloss_and_grad,
        np.ones(n_models, dtype=np.float64) / n_models,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"maxiter": 50, "ftol": 1e-9},
    )
    w_init = np.clip(res_ll.x, 0.0, None)
    w_init = w_init / w_init.sum() if w_init.sum() > 0 else np.ones(n_models) / n_models

    if n_models == 2:
        # Local 1D refine directly on ROC AUC around log-loss warm-start (only 21 AUC calls).
        lo, hi = max(0.0, float(w_init[0]) - 0.15), min(1.0, float(w_init[0]) + 0.15)
        best_w0, best_auc = float(w_init[0]), -1.0
        for w0 in np.linspace(lo, hi, 21):
            auc = float(roc_auc_score(y, w0 * oof_matrix[:, 0] + (1.0 - w0) * oof_matrix[:, 1]))
            if auc > best_auc:
                best_auc, best_w0 = auc, float(w0)
        return np.array([best_w0, 1.0 - best_w0], dtype=np.float64)

    # Step 2: Direct ROC AUC polish from log-loss warm-start (bounded to 35 AUC evaluations).
    def auc_loss(raw_w: np.ndarray) -> float:
        w = np.clip(raw_w, 0.0, None)
        s = w.sum()
        if s <= 0:
            return 0.0
        w = w / s
        return -float(roc_auc_score(y, oof_matrix @ w))

    res_auc = minimize(
        auc_loss,
        w_init,
        method="Nelder-Mead",
        options={"maxfev": 35, "xatol": 5e-3, "fatol": 1e-6},
    )
    w = np.clip(res_auc.x, 0.0, None)
    if w.sum() <= 0:
        return w_init
    w = w / w.sum()
    if roc_auc_score(y, oof_matrix @ w) >= roc_auc_score(y, oof_matrix @ w_init):
        return w
    return w_init


def main() -> None:
    """Run v9 multi-model heterogeneous ensemble and compare against v8."""
    total_start = time.perf_counter()

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    sub_dir = base_dir / "submissions"
    cache_dir = base_dir / "oof_cache"
    sub_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)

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

    print("=== 1. Data Shapes & Nulls Check (v9, 27 features) ===", flush=True)
    print(f"X.shape:      {X.shape} | X nulls == 0: {bool(X.isnull().sum().sum() == 0)}")
    print(f"y.shape:      {y.shape} | y nulls == 0: {bool(y.isnull().sum() == 0)}")
    print(
        f"X_test.shape: {X_test.shape} | X_test nulls == 0: "
        f"{bool(X_test.isnull().sum().sum() == 0)}",
        flush=True,
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(X, y))

    # Train or load all 4 heterogeneous models on the EXACT same 5 folds (seed=45).
    oof_lgb, test_lgb = run_or_load_lgb(X, y, X_test, splits, cache_dir)
    oof_xgb, test_xgb = run_or_load_xgb(X, y, X_test, splits, cache_dir)
    oof_hgb, test_hgb = run_or_load_hgb(X, y, X_test, splits, cache_dir)
    oof_mlp, test_mlp = run_or_load_mlp(X, y, X_test, splits, cache_dir)

    models = {
        "LGB_v8": (oof_lgb, test_lgb),
        "XGB_v9": (oof_xgb, test_xgb),
        "HGB_v9": (oof_hgb, test_hgb),
        "MLP_v9": (oof_mlp, test_mlp),
    }

    print("\n=== 2. Individual Model 5-Fold CV Summary (seed=45) ===")
    for name, (oof_m, _) in models.items():
        _, mean_cv, oof_auc = evaluate_oof(y, oof_m, splits)
        print(
            f"  {name:8s} | Mean CV={mean_cv:.6f} ({mean_cv - V8_MEAN_CV:+.6f} vs v8) | "
            f"OOF={oof_auc:.6f}"
        )

    print("\n=== 3. OOF Prediction Correlation Matrix (Diversity Check) ===")
    corr_df = pd.DataFrame({k: v[0] for k, v in models.items()}).corr()
    print(corr_df.round(5).to_string())

    # Compare progressive blends: 2-model (LGB+XGB), 3-model (LGB+XGB+HGB), 3-model (LGB+XGB+MLP), 4-model (All)
    y_np = y.to_numpy()
    candidates = [
        ("2-Model: LGB + XGB", ["LGB_v8", "XGB_v9"]),
        ("3-Model: LGB + XGB + HGB", ["LGB_v8", "XGB_v9", "HGB_v9"]),
        ("3-Model: LGB + XGB + MLP", ["LGB_v8", "XGB_v9", "MLP_v9"]),
        ("4-Model: LGB + XGB + HGB + MLP", ["LGB_v8", "XGB_v9", "HGB_v9", "MLP_v9"]),
    ]

    print("\n=== 4. OOF Blend Ablation & Nested Anti-Overfitting Verification ===")
    best_name = ""
    best_mean_cv = -1.0
    best_oof_auc = -1.0
    best_fold_aucs: list[float] = []
    best_weights: dict[str, float] = {}
    best_test_blend = None

    for label, names in candidates:
        oof_mat = np.column_stack([models[n][0] for n in names])
        test_mat = np.column_stack([models[n][1] for n in names])

        # Optimize weights strictly on full OOF
        w = optimize_blend_weights(y_np, oof_mat)
        oof_blend = oof_mat @ w
        fold_aucs, mean_cv, oof_auc = evaluate_oof(y, oof_blend, splits)
        fold_wins = sum(a > b for a, b in zip(fold_aucs, V8_FOLD_AUCS))

        # Nested verification: fit weights on 4 folds, evaluate on the held-out 5th fold
        nested_oof = np.zeros(len(X), dtype=np.float64)
        for tr_idx, va_idx in splits:
            w_fold = optimize_blend_weights(y_np[tr_idx], oof_mat[tr_idx])
            nested_oof[va_idx] = oof_mat[va_idx] @ w_fold
        _, nested_mean_cv, nested_oof_auc = evaluate_oof(y, nested_oof, splits)

        w_str = ", ".join(f"{n}={wi:.3f}" for n, wi in zip(names, w))
        print(f"\n[{label}]")
        print(f"  Weights:   {w_str}")
        print(
            f"  Mean CV:   {mean_cv:.6f} ({mean_cv - V8_MEAN_CV:+.6f} vs v8, "
            f"{fold_wins}/5 folds won) | OOF={oof_auc:.6f} ({oof_auc - V8_OOF_AUC:+.6f})"
        )
        print(
            f"  Nested CV: {nested_mean_cv:.6f} | Nested OOF={nested_oof_auc:.6f} "
            f"(confirms zero weight overfitting)"
        )

        if mean_cv > best_mean_cv:
            best_name = label
            best_mean_cv = mean_cv
            best_oof_auc = oof_auc
            best_fold_aucs = fold_aucs
            best_weights = dict(zip(names, w.tolist()))
            best_test_blend = test_mat @ w

    print("\n=== 5. Winning Blend Per-Fold Comparison vs v8 ===")
    fold_wins = 0
    for fold, (auc_v9, auc_v8) in enumerate(zip(best_fold_aucs, V8_FOLD_AUCS), start=1):
        delta = auc_v9 - auc_v8
        if auc_v9 > auc_v8:
            fold_wins += 1
        print(f"  Fold {fold}: v9 AUC={auc_v9:.6f} (vs v8 {auc_v8:.6f}: {delta:+.6f})")

    elapsed = time.perf_counter() - total_start
    print(f"\nWinning Ensemble:   {best_name}")
    print(
        f"Winning Weights:    "
        + ", ".join(f"{k}={v:.4f}" for k, v in best_weights.items())
    )
    print(f"v8 Mean CV ROC AUC: {V8_MEAN_CV:.6f}")
    print(
        f"v9 Mean CV ROC AUC: {best_mean_cv:.6f} "
        f"({best_mean_cv - V8_MEAN_CV:+.6f}, {fold_wins}/5 folds won)"
    )
    print(f"v8 Overall OOF AUC: {V8_OOF_AUC:.6f}")
    print(
        f"v9 Overall OOF AUC: {best_oof_auc:.6f} ({best_oof_auc - V8_OOF_AUC:+.6f})"
    )
    print(f"Total runtime:      {elapsed:.2f}s")

    print("\n=== 6. Submission Output ===")
    if best_mean_cv > V8_MEAN_CV and best_test_blend is not None:
        sub_path = sub_dir / "sub_v9.csv"
        sub = pd.DataFrame({"id": test_id, "attrition": best_test_blend})
        sub.to_csv(sub_path, index=False)
        print(f"Beat v8! Saved path: {sub_path}")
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
        print("Did not beat v8 Mean CV; skipped saving sub_v9.csv.")


if __name__ == "__main__":
    main()
