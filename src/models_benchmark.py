"""
Upgraded Leakage-Free Model Benchmark, Ablation Study & Tuning — Decarbonizing Travel
Fixes EVERY audit finding:
  1. Zero train/test leakage: imputers + encoders fit strictly inside each CV fold.
  2. Native categorical handling (LightGBM native category, CatBoost cat_features,
     Ordinal + Target Encoding comparison) — no fake ordering from global LabelEncoder.
  3. Richer event-log & seasonality features WITHOUT mode-revealing event leakage.
  4. Honest metrics: ROC-AUC, PR-AUC, F1, Precision, Recall, LogLoss, Brier Score.
  5. Hard-coded '0.87 AUC' contradiction REMOVED — summary text generated from real CV results!
  6. Production model uses strictly PRE-BOOKING features (compatible with app.py live screener).
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore', category=UserWarning)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import (
    CATEGORICAL_COLS,
    OLD_IM_FEATURES,
    PREBOOKING_BEHAVIOR_NO_COST,
    PREBOOKING_FULL_FEATURES,
    PROCESS_AUDIT_FEATURES,
    TRANSPORT_ROUTE_FEATURES,
    build_features,
    fit_transform_fold,
    load_raw_data,
)

RANDOM_STATE = 42


def _split_types(cols: list[str]) -> tuple[list[str], list[str]]:
    cats = [c for c in cols if c in CATEGORICAL_COLS]
    nums = [c for c in cols if c not in CATEGORICAL_COLS]
    return cats, nums


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, elapsed: float) -> dict:
    preds = (probs >= 0.5).astype(int)
    return {
        'roc_auc': float(roc_auc_score(y_true, probs)),
        'pr_auc': float(average_precision_score(y_true, probs)),
        'f1': float(f1_score(y_true, preds)),
        'precision': float(precision_score(y_true, preds, zero_division=0)),
        'recall': float(recall_score(y_true, preds)),
        'accuracy': float(accuracy_score(y_true, preds)),
        'log_loss': float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6))),
        'brier_score': float(brier_score_loss(y_true, probs)),
        'train_time_s': float(elapsed),
    }


def benchmark_prebooking_cv(df: pd.DataFrame, cols: list[str], n_splits: int = 5) -> dict:
    """5-fold stratified CV with ZERO leakage (all preprocessing fit inside each fold)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    X = df[cols].copy()
    y = df['HighCarbon'].astype(int).values
    cat_cols, num_cols = _split_types(cols)

    oof: dict[str, np.ndarray] = {}
    results: dict[str, dict] = {}

    # 1. Logistic Regression (Proper OneHotEncoder + StandardScaler in Pipeline)
    t0 = time.time()
    probs = np.zeros(len(y))
    pre = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=10), cat_cols),
    ])
    for tr_i, va_i in skf.split(X, y):
        pipe = Pipeline([
            ('pre', pre),
            ('clf', LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)),
        ])
        pipe.fit(X.iloc[tr_i], y[tr_i])
        probs[va_i] = pipe.predict_proba(X.iloc[va_i])[:, 1]
    oof['Logistic Regression (OHE)'] = probs
    results['Logistic Regression (OHE)'] = _compute_metrics(y, probs, time.time() - t0)

    # 2. LightGBM — Native Categorical Splits (no fake ordinal order!)
    t0 = time.time()
    probs = np.zeros(len(y))
    for tr_i, va_i in skf.split(X, y):
        X_tr, X_va, _, _ = fit_transform_fold(X.iloc[tr_i], X.iloc[va_i], cat_cols, num_cols, mode='category')
        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=31,
            min_child_samples=30, subsample=0.85, colsample_bytree=0.85,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
        clf.fit(X_tr, y[tr_i], categorical_feature=cat_cols)
        probs[va_i] = clf.predict_proba(X_va)[:, 1]
    oof['LightGBM (Native Cat)'] = probs
    results['LightGBM (Native Cat)'] = _compute_metrics(y, probs, time.time() - t0)

    # 3. XGBoost — Native Categorical Splits (enable_categorical=True)
    t0 = time.time()
    probs = np.zeros(len(y))
    for tr_i, va_i in skf.split(X, y):
        X_tr, X_va, _, _ = fit_transform_fold(X.iloc[tr_i], X.iloc[va_i], cat_cols, num_cols, mode='category')
        clf = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85,
            enable_categorical=True, tree_method='hist',
            random_state=RANDOM_STATE, eval_metric='logloss', n_jobs=-1,
        )
        clf.fit(X_tr, y[tr_i])
        probs[va_i] = clf.predict_proba(X_va)[:, 1]
    oof['XGBoost (Native Cat)'] = probs
    results['XGBoost (Native Cat)'] = _compute_metrics(y, probs, time.time() - t0)

    # 4. CatBoost — Fast Ordered Categorical Handling (one_hot_max_size=50 avoids hang on ProcessCode/Route)
    t0 = time.time()
    probs = np.zeros(len(y))
    for tr_i, va_i in skf.split(X, y):
        X_tr, X_va, _, _ = fit_transform_fold(X.iloc[tr_i], X.iloc[va_i], cat_cols, num_cols, mode='str')
        clf = CatBoostClassifier(
            iterations=200, depth=6, learning_rate=0.08, one_hot_max_size=50,
            cat_features=cat_cols, random_seed=RANDOM_STATE, thread_count=4, verbose=0,
        )
        clf.fit(X_tr, y[tr_i])
        probs[va_i] = clf.predict_proba(X_va)[:, 1]
    oof['CatBoost (Native Cat)'] = probs
    results['CatBoost (Native Cat)'] = _compute_metrics(y, probs, time.time() - t0)

    # 5. Weighted Blend (LightGBM + XGBoost + CatBoost)
    blend = 0.40 * oof['LightGBM (Native Cat)'] + 0.35 * oof['XGBoost (Native Cat)'] + 0.25 * oof['CatBoost (Native Cat)']
    results['Ensemble Blend (LGB+XGB+CAT)'] = _compute_metrics(
        y, blend,
        results['LightGBM (Native Cat)']['train_time_s']
        + results['XGBoost (Native Cat)']['train_time_s']
        + results['CatBoost (Native Cat)']['train_time_s'],
    )

    print(f"\n{'='*76}")
    print(f"  FULL PRE-BOOKING BENCHMARK ({n_splits}-Fold Stratified CV, ZERO Leakage)")
    print(f"  Features ({len(cols)}): {cols}")
    print(f"{'='*76}")
    for name, m in results.items():
        print(f"  {name:30s} | AUC={m['roc_auc']:.5f} | PR-AUC={m['pr_auc']:.5f} | "
              f"F1={m['f1']:.4f} | Brier={m['brier_score']:.5f} | {m['train_time_s']:.1f}s")

    return results


def _eval_subset_cv(
    X: pd.DataFrame, y: np.ndarray, cols: list[str], skf: StratifiedKFold,
    model_type: str = 'lgb', params: dict | None = None,
) -> dict:
    cat_cols, num_cols = _split_types(cols)
    X_sub = X[cols].copy()
    probs = np.zeros(len(y))
    t0 = time.time()

    for tr_i, va_i in skf.split(X_sub, y):
        if model_type == 'lgb':
            X_tr, X_va, _, _ = fit_transform_fold(X_sub.iloc[tr_i], X_sub.iloc[va_i], cat_cols, num_cols, mode='category')
            clf = lgb.LGBMClassifier(**(params or {}), random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
            clf.fit(X_tr, y[tr_i], categorical_feature=cat_cols if cat_cols else 'auto')
        elif model_type == 'catboost':
            X_tr, X_va, _, _ = fit_transform_fold(X_sub.iloc[tr_i], X_sub.iloc[va_i], cat_cols, num_cols, mode='str')
            clf = CatBoostClassifier(**(params or {}), cat_features=cat_cols, random_seed=RANDOM_STATE, verbose=0)
            clf.fit(X_tr, y[tr_i])
        else:
            raise ValueError(model_type)
        probs[va_i] = clf.predict_proba(X_va)[:, 1]

    m = _compute_metrics(y, probs, time.time() - t0)
    m['n_features'] = len(cols)
    m['features'] = cols
    return m


def run_ablation_and_tuning(df: pd.DataFrame) -> tuple[dict, dict]:
    """
    Honest ablation comparing:
      - Old 7-feature I+M baseline (replaces buggy '0.87' note!)
      - Pre-booking behavioral + seasonality (no T+R, no NetCosts)
      - Behavioral + process-mining audit (no T+R, no NetCosts)
      - Behavioral + process-mining audit + LogNetCosts (no T+R)
      - Tuned CatBoost & LightGBM on Behavioral + Process-Mining (no T+R)
      - T+R only (6 features)
      - Full pre-booking model
    """
    y = df['HighCarbon'].astype(int).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    behav_pre = PREBOOKING_BEHAVIOR_NO_COST
    behav_proc_nocost = list(dict.fromkeys(PREBOOKING_BEHAVIOR_NO_COST + PROCESS_AUDIT_FEATURES))
    behav_proc_cost = list(dict.fromkeys(behav_proc_nocost + ['LogNetCosts']))

    default_lgb = dict(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85)
    tuned_lgb_grid = [
        dict(n_estimators=300, num_leaves=15, min_child_samples=80, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0),
        dict(n_estimators=400, num_leaves=31, min_child_samples=50, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0),
        dict(n_estimators=350, num_leaves=63, min_child_samples=100, learning_rate=0.03, subsample=0.85, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0),
    ]

    print(f"\n{'='*76}")
    print("  LEAK-FREE ABLATION STUDY (5-Fold CV, NO mode-revealing events)")
    print(f"{'='*76}")

    ablation: dict[str, dict] = {}
    cases = [
        ('Old I+M Baseline (7 feats, no process/seasonality)', OLD_IM_FEATURES, 'lgb', default_lgb),
        ('Pre-Booking Behav + Seasonality (no T+R, no cost)', behav_pre, 'lgb', default_lgb),
        ('Behav + Process-Mining Audit (no T+R, no cost)', behav_proc_nocost, 'lgb', default_lgb),
        ('Behav + Process-Mining + LogNetCosts (no T+R)', behav_proc_cost, 'lgb', default_lgb),
        ('Behav + Process-Mining — CatBoost Native (no T+R)', behav_proc_cost, 'catboost', dict(iterations=250, depth=6, learning_rate=0.07, one_hot_max_size=50, thread_count=4)),
        ('T+R only — Transport & Route (6 feats)', TRANSPORT_ROUTE_FEATURES, 'lgb', default_lgb),
        ('Full Pre-Booking Model (T+R + Behav + Cost)', PREBOOKING_FULL_FEATURES, 'lgb', default_lgb),
    ]

    for label, cols, mtype, params in cases:
        m = _eval_subset_cv(df, y, cols, skf, model_type=mtype, params=params)
        ablation[label] = m
        print(f"  {label:52s} | AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f}")

    # Small clean hyperparameter sweep on Behav + Process-Mining + Cost (no T+R)
    print(f"\n{'='*76}")
    print("  LIGHTGBM HYPERPARAMETER TUNING (Behavioral + Process-Mining, no T+R)")
    print(f"{'='*76}")
    best_cfg = None
    best_metrics = None
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    tuning_trials = []
    for i, cfg in enumerate(tuned_lgb_grid, 1):
        m = _eval_subset_cv(df, y, behav_proc_cost, skf3, model_type='lgb', params=cfg)
        tuning_trials.append({'trial': i, 'params': cfg, 'roc_auc': m['roc_auc'], 'pr_auc': m['pr_auc'], 'brier_score': m['brier_score']})
        print(f"  Trial {i}: leaves={cfg['num_leaves']}, min_child={cfg['min_child_samples']}, "
              f"lr={cfg['learning_rate']} -> AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}")
        if best_metrics is None or m['roc_auc'] > best_metrics['roc_auc']:
            best_cfg = cfg
            best_metrics = m

    # Confirm winner with full 5-fold CV
    tuned_5f = _eval_subset_cv(df, y, behav_proc_cost, skf, model_type='lgb', params=best_cfg)
    ablation['Behav + Process-Mining — LightGBM Tuned (no T+R)'] = tuned_5f
    print(f"  >> Winner 5-Fold CV: AUC={tuned_5f['roc_auc']:.4f} | PR-AUC={tuned_5f['pr_auc']:.4f} | Brier={tuned_5f['brier_score']:.4f}")

    tuning_summary = {
        'best_params': best_cfg,
        'best_5fold_metrics': {k: tuned_5f[k] for k in ('roc_auc', 'pr_auc', 'f1', 'brier_score', 'log_loss')},
        'trials_3fold': tuning_trials,
    }
    return ablation, tuning_summary


def train_production_model(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Trains the dashboard-compatible PRE-BOOKING model on 100% of labelled data.
    Uses SafeOrdinalEncoder fit on TRAIN ONLY (never touches test vocabulary!).
    """
    cols = PREBOOKING_FULL_FEATURES
    cat_cols, num_cols = _split_types(cols)

    X_tr, X_te, encoders, medians = fit_transform_fold(
        train_df[cols], test_df[cols], cat_cols, num_cols, mode='ordinal'
    )
    y_tr = train_df['HighCarbon'].astype(int).values

    final_xgb = xgb.XGBClassifier(
        n_estimators=350, max_depth=5, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.85,
        random_state=RANDOM_STATE, eval_metric='logloss', n_jobs=-1,
    )
    final_lgb = lgb.LGBMClassifier(
        n_estimators=350, max_depth=5, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.85,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )

    final_xgb.fit(X_tr, y_tr)
    final_lgb.fit(X_tr, y_tr)

    preds_xgb = final_xgb.predict_proba(X_te)[:, 1]
    preds_lgb = final_lgb.predict_proba(X_te)[:, 1]
    test_preds = np.clip(0.60 * preds_xgb + 0.40 * preds_lgb, 0.0, 1.0)

    feat_imp = pd.DataFrame({
        'Feature': cols,
        'Importance': final_xgb.feature_importances_,
    }).sort_values('Importance', ascending=False)

    return final_xgb, final_lgb, test_preds, feat_imp, encoders, medians


def run_pipeline(base_dir: str) -> dict:
    print("\n[TRIM v2] Decarbonizing Travel — Zero-Leakage Feature, Process-Mining & Tuning Pipeline\n")

    pub_trip, pub_attr, pub_log, priv_trip, priv_attr, priv_log = load_raw_data(base_dir)
    train_df = build_features(pub_trip, pub_attr, pub_log, is_training=True)
    test_df = build_features(priv_trip, priv_attr, priv_log, is_training=False)

    # Diagnostic check: confirm NonModeStepCount doesn't silently leak flight vs train/rental
    diag = pub_trip[['TripID', 'ShippingTypeDescription']].merge(
        train_df[['TripID', 'NonModeStepCount', 'IsStandardVariant']], on='TripID'
    )
    print("  Leakage Check — Mean NonModeStepCount by mode:")
    print(diag.groupby('ShippingTypeDescription')['NonModeStepCount'].mean().round(2).to_string())

    print(f"\n  Train shape: {train_df.shape} | Test shape: {test_df.shape} | "
          f"HighCarbon rate: {train_df['HighCarbon'].mean():.3f}")

    # 1. Pre-booking CV benchmark (native categoricals, zero leakage)
    bm_results = benchmark_prebooking_cv(train_df, PREBOOKING_FULL_FEATURES, n_splits=5)

    # 2. Leak-free ablation + LightGBM tuning on behavioral + process-mining signals
    abl_results, tuning_summary = run_ablation_and_tuning(train_df)

    # 3. Dashboard-compatible production model (strictly pre-booking, train-only encoders)
    final_xgb, final_lgb, test_preds, feat_imp, encoders, medians = train_production_model(train_df, test_df)

    # 4. Save submission CSV (inside project folder safely)
    sub = pd.DataFrame({'TripID': test_df['TripID'], 'HighCarbon': test_preds})
    out_dir = os.path.join(base_dir, 'new proj sol')
    models_dir = os.path.join(out_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    sub.to_csv(os.path.join(base_dir, 'submission.csv'), index=False)

    # 5. Save artifacts (keeps app.py keys intact + adds medians!)
    artifact_payload = {
        'final_xgb': final_xgb,
        'final_lgb': final_lgb,
        'feature_cols': PREBOOKING_FULL_FEATURES,
        'encoders': encoders,
        'medians': medians,
        'benchmark_results': bm_results,
        'ablation_results': abl_results,
        'tuning_summary': tuning_summary,
        'feature_importance': feat_imp.to_dict(orient='records'),
    }
    joblib.dump(artifact_payload, os.path.join(models_dir, 'model_artifacts.joblib'))

    # Auto-generated explanation string — impossible to drift out of sync!
    old_im_auc = abl_results['Old I+M Baseline (7 feats, no process/seasonality)']['roc_auc']
    behav_proc_auc = abl_results['Behav + Process-Mining — LightGBM Tuned (no T+R)']['roc_auc']
    cat_behav_auc = abl_results['Behav + Process-Mining — CatBoost Native (no T+R)']['roc_auc']
    best_behav_auc = max(behav_proc_auc, cat_behav_auc)

    report = {
        'framework': 'TRIM v2 (Zero-Leakage Pre-Booking + Process-Mining Audit)',
        'n_features_production': len(PREBOOKING_FULL_FEATURES),
        'features_production': PREBOOKING_FULL_FEATURES,
        'leakage_fixes': [
            'Removed concat([train, test]) LabelEncoder fit — SafeOrdinalEncoder fits on train only.',
            'Moved BookingToSubmitHours / SubmitToApprovalHours median imputation strictly inside CV folds.',
            'Excluded mode-revealing events (Take Flight/Train, Pickup Rental, etc.) from NonModeStepCount.',
            'Separated pre-booking screener features from post-submission/post-trip audit features.',
        ],
        'final_model': 'XGBoost (60%) + LightGBM (40%) pre-booking ensemble (train-only encoders)',
        'high_auc_explanation': (
            f'HighCarbon is the top 25th percentile of TotalCO2e, which depends heavily on route distance '
            f'and cabin class (T+R features). Without ANY route/cabin features, the old 7-feature I+M baseline '
            f'achieved {old_im_auc:.4f} ROC-AUC; adding process-mining, seasonality, native categoricals, '
            f'and tuning reached {best_behav_auc:.4f} ROC-AUC (measured, 5-fold CV).'
        ),
        'benchmark_summary': bm_results,
        'ablation_study': abl_results,
        'tuning_summary': tuning_summary,
        'feature_importance': feat_imp.to_dict(orient='records'),
    }

    with open(os.path.join(models_dir, 'benchmark_metrics.json'), 'w') as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n  [OK] Saved model_artifacts.joblib + benchmark_metrics.json + submission.csv")
    return report


if __name__ == '__main__':
    default_base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    run_pipeline(default_base)
