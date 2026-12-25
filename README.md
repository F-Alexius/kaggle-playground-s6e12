# Kaggle Playground Series S6E12: Predicting Employee Attrition

Reproducible LightGBM baseline and single-variable ablation experiments for [Playground Series - Season 6, Episode 12 (Predicting Employee Attrition)](https://www.kaggle.com/competitions/playground-series-s6e12).

## Overview

- **Task**: Binary classification (`attrition`: `'Yes'` → `1`, `'No'` → `0`)
- **Evaluation Metric**: Area Under the ROC Curve (**ROC AUC**)
- **Dataset Summary**:
  - `train.csv`: `699,689` rows × `29` columns (`27` features after dropping `id` and `attrition`, `0` missing values, positive rate `'Yes'` = `17.79%`)
  - `test.csv`: `299,867` rows × `28` columns (`0` missing values)

## Validation & Anti-Leakage Design

- **Split**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=45)` to preserve the `17.79%` attrition rate across all 5 folds and keep validation splits identical across experiments.
- **Categorical Encoding**: The 6 categorical columns (`gender`, `marital_status`, `education_level`, `department`, `job_role`, `work_mode`) are cast using `pd.CategoricalDtype` fitted strictly on the training set before CV/test inference.
- **Test Inference**: 5-fold averaged probability predictions (`model.predict_proba(X_test)[:, 1]`).

## Ablation Study

All experiments lock the exact same 5-fold stratified split (`random_state=45`) and change only **one variable** per iteration:

| Version | Script | Single Change | 5-Fold Mean CV (`ROC AUC`) | Overall OOF | Public LB | Decision |
|---|---|---|---:|---:|---:|---|
| `v0` | `baseline_v0.py` | Drop `id` + all 27 raw features (6 categorical) + default `LGBMClassifier` | `0.834679` | `0.834666` | `0.83633` | Baseline (Kept) |
| `v1` | `exp_v1.py` | `v0` + single feature `burnout_minus_engagement = burnout_score - engagement_score` | `0.834251` (`-0.000428`, 0/5 folds) | `0.834242` | — | **Deleted** (ranked #1 in gain `563,331` yet hurt all 5 folds) |
| `v2` | `exp_v2.py` | Revert `v1` + `n_estimators=1000, learning_rate=0.05` + `early_stopping(50)` (`best_iter`: 271–341) | `0.834995` (`+0.000316`, 5/5 folds) | `0.834984` | `0.83657` (`+0.00024`) | Kept |
| `v3` | `exp_v3.py` | `v2` + `colsample_bytree=0.7` (`best_iter`: 256–384) | `0.835178` (`+0.000183` vs `v2`) | `0.835166` | `0.83661` (`+0.00004`) | Kept |
| `v4` | `exp_v4.py` | `v3` + `subsample=0.75, subsample_freq=1` (`best_iter`: 336–414) | `0.835303` (`+0.000125` vs `v3`, 5/5 folds) | `0.835292` | `0.83688` (`+0.00027`) | Kept |
| `v5` | `exp_v5.py` | `v4` + `min_child_samples=200` (`best_iter`: 279–417) | `0.835406` (`+0.000103` vs `v4`, 4/5 folds) | `0.835394` | `0.83696` (`+0.00008`) | Kept |
| `v6` | `exp_v6.py` | `v5` + `reg_lambda=20` (`best_iter`: 326–463) | `0.835537` (`+0.000131` vs `v5`, 5/5 folds) | `0.835528` | `0.83705` (`+0.00009`) | Kept |
| `v7` | `exp_v7.py` | `v6` + `num_leaves=20` (`best_iter`: 425–720) | `0.835643` (`+0.000106` vs `v6`, 4/5 folds) | `0.835636` | `0.83713` (`+0.00008`) | Kept |
| `v8` | `exp_v8.py` | `v7` + `reg_alpha=5` (tested `3/5/10`; `best_iter`: 433–549) | `0.835678` (`+0.000035` vs `v7`, 3/5 folds) | `0.835669` | `0.83708` (`-0.00005`) | Kept (Single-model plateau) |
| `v9` | `exp_v9.py` | Same 5-fold `seed=45` heterogeneous OOF blend (`v8`-based, with `reg_alpha=5`): `0.459 LGB_v8` + `0.484 XGB_gpu` + `0.057 MLP` (`HGB` `0.000`; Nested CV `0.835862`) | `0.835864` (`+0.000186` vs `v8`, 5/5 folds) | `0.835855` | `0.83714` (`+0.00006` vs `v8`) | Kept (Replaced by `v10`) |
| `v10` | `exp_v10.py` | **Director's `v7`-based redo (no `reg_alpha`)**: same 5-fold `seed=45` OOF blend `0.421 LGB_v7` + `0.520 XGB_v7` (`0.835714` solo) + `0.059 MLP` (`HGB` `0.000`; Nested CV `0.835879`) | **`0.835882`** (`+0.000239` vs `v7`, `+0.000018` vs `v9`, **5/5 folds**) | **`0.835873`** | **`0.83720`** (`+0.00007` vs `v7`, `+0.00006` vs `v9`) | **Kept (New Best CV & Best LB; broke `0.8372`!)** |

## Key Engineering Takeaways

1. **CV–LB Alignment & Plateau Signal**: Local 5-fold CV gains consistently translated into Public LB gains across 7 consecutive iterations (`0.83633 -> 0.83657 -> 0.83661 -> 0.83688 -> 0.83696 -> 0.83705 -> 0.83713`), confirming zero data leakage. On `v8`, CV still edged up (`+0.000035`) while Public LB dipped slightly (`0.83713 -> 0.83708`), signaling that single-model LightGBM regularization has reached diminishing returns and `~20%` Public LB sampling noise now exceeds `~3e-5` CV deltas.
2. **High Feature Gain != Better CV**: In `v1`, `burnout_minus_engagement` ranked #1 in split gain (`563,331`) by greedily replacing splits on `burnout_score` and `engagement_score`, yet degraded every single fold (`0/5` wins). Always decide by controlled CV ablation, not gain rank alone.
3. **Capacity + Early Stopping**: The default 100 trees in `v0` underfit ~700k rows; lowering `learning_rate` to `0.05` with `early_stopping(50)` converged cleanly around `271–341` trees across folds.
4. **Feature Subsampling (`colsample_bytree=0.7`)**: Because two features (`engagement_score`, `burnout_score`) dominated split gain by ~10x, hiding 30% of columns per tree reduced tree correlation, increased convergence depth slightly (`256–384` trees), and lifted both 5-fold CV (`+0.000183`) and Public LB (`+0.00004`).
5. **Row Subsampling (`subsample=0.75, subsample_freq=1`)**: Pairing row subsampling with `subsample_freq=1` (otherwise LightGBM defaults to `0` and silently disables bagging) further reduced variance across trees, extended convergence to `336–414` trees, and beat `v3` on all 5 folds (`+0.000125` Mean CV, `+0.000126` OOF, and `+0.00027` Public LB to `0.83688`).
6. **Leaf Size Regularization (`min_child_samples=200`)**: With ~560k training rows per fold, raising the minimum leaf sample threshold from LightGBM's default `20` to `200` prevented tiny coincidental leaves from overfitting, winning `4/5` folds and pushing 5-fold Mean CV past `0.8354` (`0.835406`, `+0.000103` vs `v4`; OOF `0.835394`, `+0.000102`; Public LB `0.83696`, `+0.00008`).
7. **L2 Leaf Weight Regularization (`reg_lambda=20`)**: Adding L2 penalty on top of `v5` damped extreme leaf predictions on noisier/smaller leaves while barely affecting large high-confidence leaves, smoothly extending convergence (`326–463` trees) and beating `v5` on all 5 folds (`5/5` wins) to reach 5-fold Mean CV `0.835537` (`+0.000131`), Overall OOF `0.835528` (`+0.000134`), and Public LB `0.83705` (`+0.00009`, breaking `0.837`).
8. **Tree Complexity Control (`num_leaves=20`)**: Tightening LightGBM's maximum leaves per tree from default `31` to `20` on top of `v6` prevented individual trees from overfitting fine noise splits while allowing boosting to relay further (`best_iter`: `425–720`, well under the `1000` cap), winning `4/5` folds and lifting 5-fold Mean CV past `0.8356` (`0.835643`, `+0.000106` vs `v6`), Overall OOF to `0.835636` (`+0.000108`), and Public LB to `0.83713` (`+0.00008`, breaking `0.8371`).
9. **L1 Leaf Weight Regularization (`reg_alpha=5`) & Diminishing Returns**: Testing `reg_alpha` across `3 / 5 / 10` on top of `v7` produced a clean sweet spot at `reg_alpha=5` (`0.835632` at `3`, `0.835678` at `5`, `0.835653` at `10`), nudging 5-fold Mean CV (`+0.000035`, `3/5` folds won) and Overall OOF (`0.835669`, `+0.000033`) to new highs while Public LB dipped slightly (`0.83708`, `-0.00005`). Together with the small `+0.000035` delta, this marks the regularization plateau for a single LightGBM model.
10. **Heterogeneous Multi-Model Blending Breaks the Plateau (`v9`)**: Locking the exact same 5 folds (`seed=45`) and caching OOF/test predictions for four model families (`LGB_v8` `0.835678`, GPU depth-wise `XGB_v9` `0.835688`, `sklearn HGB_v9` `0.835163`, and leak-free in-fold standardized `MLP_v9` neural net `0.831277`) confirmed "strength + diversity" in action: `HGB_v9` had a much higher standalone score than `MLP_v9` yet received `0.000` weight due to high tree-to-tree correlation (`0.9969`), while `MLP_v9` (lowest correlation `0.9798`) earned `5.7%` weight and lifted `LGB + XGB` (`0.835846`, `+0.000168`) further to `0.835864` (`+0.000186` vs `v8`, 5/5 folds won; OOF `0.835855`) and Public LB `0.83714`. Nested out-of-fold weight verification (`0.835862`) confirmed zero weight overfitting.
11. **Sharper Base Models Blend Better (`v10`, `v7`-Based Redo Without `reg_alpha=5`)**: Noticing that `v8`'s `reg_alpha=5` had previously dipped Public LB (`0.83713 -> 0.83708`), rebuilding the blend cleanly on `v7` (removing L1 `reg_alpha=5` from both LightGBM and XGBoost) immediately boosted standalone GPU `XGB_v7` to `0.835714` (`+0.000026`), lowered LGB–XGB prediction correlation (`0.99740 -> 0.99712`, preserving finer complementary splits), and propelled the 3-model blend (`0.421 LGB_v7 + 0.520 XGB_v7 + 0.059 MLP`) to a new all-time high **5-fold Mean CV `0.835882` (`+0.000239` vs `v7`, `+0.000018` vs `v9`, 5/5 folds won; OOF `0.835873`; Nested CV `0.835879`)** and **Public LB `0.83720` (`+0.00006` vs `v9`, breaking `0.8372`)**. Key takeaway: over-regularizing base models with L1 pruning can erode both individual sharpness and cross-model diversity when ensembling.

## Project Structure

```text
kaggle_s6e12/
├── .gitignore          # Excludes data/, submissions/, oof_cache/, *.csv, *.zip, *.npy, caches
├── README.md           # Project overview & ablation log
├── requirements.txt    # Minimal dependencies
├── baseline_v0.py      # 5-fold LightGBM baseline (CV 0.834679 / LB 0.83633)
├── exp_v1.py           # Rejected feature ablation (CV 0.834251)
├── exp_v2.py           # Tuned LightGBM + early stopping (CV 0.834995 / LB 0.83657)
├── exp_v3.py           # LightGBM + colsample_bytree=0.7 (CV 0.835178 / LB 0.83661)
├── exp_v4.py           # LightGBM + subsample=0.75, subsample_freq=1 (CV 0.835303 / LB 0.83688)
├── exp_v5.py           # LightGBM + min_child_samples=200 (CV 0.835406 / LB 0.83696)
├── exp_v6.py           # LightGBM + reg_lambda=20 (CV 0.835537 / LB 0.83705)
├── exp_v7.py           # LightGBM + num_leaves=20 (CV 0.835643 / LB 0.83713, 4/5 folds won)
├── exp_v8.py           # Best single-model LightGBM + reg_alpha=5 (CV 0.835678 / LB 0.83708)
├── exp_v9.py           # v8-based heterogeneous blend: LGB_v8 + XGB_gpu + MLP (CV 0.835864 / LB 0.83714)
└── exp_v10.py          # Best CV & LB v7-based blend (no L1): LGB_v7 + XGB_v7 + MLP (CV 0.835882 / LB 0.83720)
```

## Quick Reproduce

```bash
pip install -r requirements.txt
# Download Kaggle S6E12 CSVs into ./data/
python exp_v10.py
```
