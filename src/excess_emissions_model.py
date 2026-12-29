"""
v3 — Excess / Avoidable Flight Emissions Model (Standalone Addition — Does NOT touch v2!)
Project: Decarbonizing Business Travel

WHY v3 EXISTS (Solves v2's 0.9993 formula-reconstruction circularity):
  - v2's full model predicted HighCarbon (top-25% TotalCO2e) using Route + Cabin, which
    effectively reconstructs Distance x EmissionFactor.
  - v3 instead scopes to FLIGHT trips on routes with an Economy Flight baseline and asks:
      "Given route & booking context (NO mode, NO cabin, NO NetCosts, NO CO2e cols),
       will this flight emit > 1.5x the route's Economy Flight median TransportCO2e?"

CRITICAL LEAKAGE & PROXY SAFEGUARDS:
  1. Target uses TransportCO2e (Departure_CO2e + Return_CO2e), NOT TotalCO2e, so
     HotelNights cannot leak Hotel_CO2e into the label.
  2. Route Economy median baseline is computed STRICTLY on each training fold (no test peek).
  3. All imputers and encoders fit strictly inside each training fold.
  4. OutOfPolicy is audited explicitly in its OWN ablation (Set A WITHOUT vs Set B WITH)
     because Economy Flight is only ~1% OutOfPolicy vs ~47% for Business/First Class!
  5. Mode-revealing events (Take Flight, Flight Delay, etc.) are excluded via data_preprocessing.
  6. Note: Does NOT touch v2 artifacts (model_artifacts.joblib, benchmark_metrics.json, app.py).
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings('ignore', category=UserWarning)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import (
    CATEGORICAL_COLS,
    build_features,
    fit_transform_fold,
    load_raw_data,
)

RANDOM_STATE = 42
EXCESS_MULTIPLIER = 1.5
TOP_K_FRAC = 0.10

# STRICTLY pre-booking, NO mode, NO cabin, NO NetCosts, NO OutOfPolicy (tests pure context!)
SET_A_STRICT_CONTEXT = [
    'Route', 'DepContinent', 'IsIntercontinental',
    'HotelNights', 'Purpose', 'BusinessUnit', 'DaysPreapproved',
    'SubmitMonth', 'SubmitDayOfWeek', 'SubmitHour', 'IsWeekendSubmit',
]

# Adds BookingToSubmitHours + OutOfPolicyFlag (flagged explicitly for reverse-causality risk!)
SET_B_WITH_POLICY = SET_A_STRICT_CONTEXT + ['BookingToSubmitHours', 'OutOfPolicyFlag']

# Adds non-mode process-mining / post-submission audit features
SET_C_WITH_PROCESS = SET_B_WITH_POLICY + [
    'SubmitToApprovalHours', 'NonModeStepCount', 'OutOfOrderFlag',
    'NumReworkOrEdits', 'HasReworkOrEdit', 'ExpenseDeniedFlag',
    'ExpenseDenialReason', 'ExpenseReimbReason', 'ProcessCode',
    'IsStandardVariant', 'ExtensionLength', 'HasTripExtension',
]

# Hard forbidden list (any hit fails assertion immediately)
FORBIDDEN_COLS = {
    'ShippingTypeDescription', 'ShippingType',
    'IsPremiumFlight', 'IsTrain', 'LogNetCosts', 'NetCosts',
    'Departure_CO2e', 'Return_CO2e', 'Hotel_CO2e',
    'Spend_CO2e', 'TotalCO2e', 'HighCarbon', 'TransportCO2e',
}


def _split_types(cols: list[str]) -> tuple[list[str], list[str]]:
    cats = [c for c in cols if c in CATEGORICAL_COLS]
    nums = [c for c in cols if c not in CATEGORICAL_COLS]
    return cats, nums


def _business_metrics(
    y_true: np.ndarray, probs: np.ndarray, excess_kg: np.ndarray, top_frac: float = TOP_K_FRAC
) -> dict:
    """Computes ML + business-utility metrics (no test-set threshold snooping!)."""
    k = max(1, int(round(len(y_true) * top_frac)))
    top_idx = np.argsort(-probs)[:k]
    prec_at_k = float(y_true[top_idx].mean())
    total_excess = float(np.maximum(excess_kg, 0.0).sum())
    captured_excess_pct = (
        float(np.maximum(excess_kg[top_idx], 0.0).sum() / total_excess * 100.0)
        if total_excess > 0 else 0.0
    )
    preds_05 = (probs >= 0.5).astype(int)
    return {
        'roc_auc': float(roc_auc_score(y_true, probs)),
        'pr_auc': float(average_precision_score(y_true, probs)),
        'brier_score': float(brier_score_loss(y_true, probs)),
        'f1_at_0.5': float(f1_score(y_true, preds_05, zero_division=0)),
        'precision_at_0.5': float(precision_score(y_true, preds_05, zero_division=0)),
        'recall_at_0.5': float(recall_score(y_true, preds_05, zero_division=0)),
        f'precision_top_{int(top_frac*100)}pct': prec_at_k,
        f'excess_co2_captured_top_{int(top_frac*100)}pct': round(captured_excess_pct, 2),
    }


def _compute_fold_target(
    tr_meta: pd.DataFrame, va_meta: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Economy Flight median TransportCO2e per Route strictly on TRAIN fold,
    then labels both train and val folds (zero baseline leakage!).
    """
    econ_mask = tr_meta['ShippingTypeDescription'] == 'Economy Flight'
    route_med = tr_meta.loc[econ_mask].groupby('Route')['TransportCO2e'].median()
    global_econ_med = float(tr_meta.loc[econ_mask, 'TransportCO2e'].median())

    tr_base = tr_meta['Route'].map(route_med).fillna(global_econ_med).values
    va_base = va_meta['Route'].map(route_med).fillna(global_econ_med).values

    tr_excess_kg = tr_meta['TransportCO2e'].values - tr_base
    va_excess_kg = va_meta['TransportCO2e'].values - va_base

    y_tr = (tr_meta['TransportCO2e'].values > EXCESS_MULTIPLIER * tr_base).astype(int)
    y_va = (va_meta['TransportCO2e'].values > EXCESS_MULTIPLIER * va_base).astype(int)
    return y_tr, y_va, tr_excess_kg, va_excess_kg, va_base


def run_cv_experiment(
    df: pd.DataFrame,
    meta: pd.DataFrame,
    cols: list[str],
    model_name: str,
    n_splits: int = 5,
) -> dict:
    # Hard anti-leak assertion
    bad = FORBIDDEN_COLS.intersection(cols)
    assert not bad, f"FORBIDDEN LEAKING FEATURES IN {model_name}: {bad}"

    cat_cols, num_cols = _split_types(cols)
    strat_key = meta['IsPremiumFlag'].astype(int).values  # stratify on underlying mode flag
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    oof_probs = np.zeros(len(df))
    oof_probs_cal = np.zeros(len(df))
    oof_y = np.zeros(len(df), dtype=int)
    oof_excess = np.zeros(len(df))
    fold_aucs: list[float] = []
    t0 = time.time()

    for tr_i, va_i in skf.split(df, strat_key):
        y_tr, y_va, _, va_excess_kg, _ = _compute_fold_target(meta.iloc[tr_i], meta.iloc[va_i])
        oof_y[va_i] = y_va
        oof_excess[va_i] = va_excess_kg

        X_tr_raw = df.iloc[tr_i][cols].copy()
        X_va_raw = df.iloc[va_i][cols].copy()

        # Inner val split inside train fold ONLY for Isotonic calibration check
        n_tr = len(tr_i)
        rng = np.random.RandomState(RANDOM_STATE)
        perm = rng.permutation(n_tr)
        cal_cut = int(0.85 * n_tr)
        fit_idx, cal_idx = perm[:cal_cut], perm[cal_cut:]

        if model_name == 'Dummy (Prior)':
            clf = DummyClassifier(strategy='prior')
            clf.fit(X_tr_raw, y_tr)
            p_va = clf.predict_proba(X_va_raw)[:, 1]
            p_va_cal = p_va

        elif model_name == 'Logistic Regression (OHE)':
            pre = ColumnTransformer([
                ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=10), cat_cols),
            ])
            pipe = Pipeline([
                ('pre', pre),
                ('clf', LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)),
            ])
            pipe.fit(X_tr_raw, y_tr)
            p_va = pipe.predict_proba(X_va_raw)[:, 1]

            # Calibration strictly on inner slice of train fold
            pipe_cal = Pipeline([
                ('pre', pre),
                ('clf', LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)),
            ])
            pipe_cal.fit(X_tr_raw.iloc[fit_idx], y_tr[fit_idx])
            iso = IsotonicRegression(out_of_bounds='clip').fit(
                pipe_cal.predict_proba(X_tr_raw.iloc[cal_idx])[:, 1], y_tr[cal_idx]
            )
            p_va_cal = iso.predict(p_va)

        elif model_name == 'LightGBM (Native Cat)':
            X_tr, X_va, _, _ = fit_transform_fold(X_tr_raw, X_va_raw, cat_cols, num_cols, mode='category')
            clf = lgb.LGBMClassifier(
                n_estimators=300, num_leaves=31, min_child_samples=50,
                learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.5, reg_lambda=2.0,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            )
            clf.fit(X_tr, y_tr, categorical_feature=cat_cols if cat_cols else 'auto')
            p_va = clf.predict_proba(X_va)[:, 1]

            # Inner calibration
            X_fit, X_cal, _, _ = fit_transform_fold(
                X_tr_raw.iloc[fit_idx], X_tr_raw.iloc[cal_idx], cat_cols, num_cols, mode='category'
            )
            clf_cal = lgb.LGBMClassifier(
                n_estimators=300, num_leaves=31, min_child_samples=50,
                learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.5, reg_lambda=2.0,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            )
            clf_cal.fit(X_fit, y_tr[fit_idx], categorical_feature=cat_cols if cat_cols else 'auto')
            iso = IsotonicRegression(out_of_bounds='clip').fit(
                clf_cal.predict_proba(X_cal)[:, 1], y_tr[cal_idx]
            )
            p_va_cal = iso.predict(p_va)

        elif model_name == 'LightGBM (Reg d=3)':
            X_tr, X_va, _, _ = fit_transform_fold(X_tr_raw, X_va_raw, cat_cols, num_cols, mode='category')
            clf = lgb.LGBMClassifier(
                n_estimators=200, num_leaves=7, max_depth=3, min_child_samples=150,
                learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=2.0, reg_lambda=10.0,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            )
            clf.fit(X_tr, y_tr, categorical_feature=cat_cols if cat_cols else 'auto')
            p_va = clf.predict_proba(X_va)[:, 1]
            p_va_cal = p_va

        elif model_name == 'XGBoost (d=3 Native Cat)':
            X_tr, X_va, _, _ = fit_transform_fold(X_tr_raw, X_va_raw, cat_cols, num_cols, mode='category')
            clf = xgb.XGBClassifier(
                n_estimators=250, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=1.0, reg_lambda=5.0,
                enable_categorical=True, tree_method='hist',
                random_state=RANDOM_STATE, eval_metric='logloss', n_jobs=-1,
            )
            clf.fit(X_tr, y_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
            p_va_cal = p_va

        elif model_name == 'CatBoost (Native Cat)':
            X_tr, X_va, _, _ = fit_transform_fold(X_tr_raw, X_va_raw, cat_cols, num_cols, mode='str')
            clf = CatBoostClassifier(
                iterations=250, depth=6, learning_rate=0.06, one_hot_max_size=50,
                cat_features=cat_cols, random_seed=RANDOM_STATE, thread_count=4, verbose=0,
            )
            clf.fit(X_tr, y_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
            p_va_cal = p_va  # skip 2nd fit to keep runtime fast; LightGBM checks isotonic effect

        else:
            raise ValueError(f"Unknown model: {model_name}")

        oof_probs[va_i] = p_va
        oof_probs_cal[va_i] = p_va_cal
        fold_aucs.append(float(roc_auc_score(y_va, p_va)))

    elapsed = time.time() - t0
    m = _business_metrics(oof_y, oof_probs, oof_excess)
    m['fold_aucs'] = [round(x, 4) for x in fold_aucs]
    m['roc_auc_fold_mean'] = round(float(np.mean(fold_aucs)), 4)
    m['roc_auc_fold_std'] = round(float(np.std(fold_aucs)), 4)
    m['brier_isotonic_inner'] = float(brier_score_loss(oof_y, oof_probs_cal))
    m['positive_rate'] = float(oof_y.mean())
    m['n_features'] = len(cols)
    m['train_time_s'] = round(elapsed, 2)
    m['oof_y'] = oof_y
    m['oof_probs'] = oof_probs
    return m


def _slice_audit(meta: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray, by_col: str, top_n: int = 6) -> list[dict]:
    """Per-route / per-BU slice check to detect hidden weak segments."""
    tmp = pd.DataFrame({'slice': meta[by_col].astype(str).values, 'y': y_true, 'p': probs})
    out = []
    for k, g in tmp.groupby('slice'):
        if len(g) < 500 or g['y'].nunique() < 2:
            continue
        out.append({
            'slice': k,
            'n': int(len(g)),
            'pos_rate': round(float(g['y'].mean()), 3),
            'roc_auc': round(float(roc_auc_score(g['y'], g['p'])), 4),
            'brier': round(float(brier_score_loss(g['y'], g['p'])), 4),
        })
    out.sort(key=lambda r: r['n'], reverse=True)
    return out[:top_n]


def run_v3(base_dir: str) -> dict:
    print("\n[v3] Excess / Avoidable Flight Emissions Model (Leak-Free, Non-Circular)\n")

    pub_trip, pub_attr, pub_log, _, _, _ = load_raw_data(base_dir)
    full_feats = build_features(pub_trip, pub_attr, pub_log, is_training=True)

    # Filter strictly to FLIGHT trips on routes with an Economy Flight baseline
    trip_ext = pub_trip.copy()
    trip_ext['Route'] = trip_ext['DepartureLocationCity'].astype(str) + ' -> ' + trip_ext['ArrivalLocationCity'].astype(str)
    trip_ext['TransportCO2e'] = trip_ext['Departure_CO2e'] + trip_ext['Return_CO2e']

    econ_routes = set(trip_ext.loc[trip_ext['ShippingTypeDescription'] == 'Economy Flight', 'Route'].unique())
    flight_mask = (
        trip_ext['ShippingTypeDescription'].str.contains('Flight')
        & trip_ext['Route'].isin(econ_routes)
    )
    meta = trip_ext.loc[flight_mask, ['TripID', 'Route', 'BusinessUnit', 'ShippingTypeDescription', 'OutOfPolicy', 'TransportCO2e']].copy()
    meta['IsPremiumFlag'] = meta['ShippingTypeDescription'].isin(['Business Class Flight', 'First Class Flight'])
    meta = meta.reset_index(drop=True)

    df = meta[['TripID']].merge(full_feats, on='TripID', how='left').reset_index(drop=True)

    # Data-sanity diagnostic: why OutOfPolicy MUST be ablated separately
    oop_by_mode = (
        trip_ext.groupby('ShippingTypeDescription')['OutOfPolicy']
        .apply(lambda s: round(float((s == 'Yes').mean() * 100), 1))
        .sort_values(ascending=False)
        .to_dict()
    )
    print("  [Audit] Scope: Flight trips on Economy-referenced routes")
    print(f"    n_flights={len(df):,} | n_routes={meta['Route'].nunique()} | "
          f"Premium share={meta['IsPremiumFlag'].mean():.3f}")
    print("  [Audit] OutOfPolicy='Yes' % by mode (proxy risk!):")
    for k, v in oop_by_mode.items():
        print(f"    {k:25s}: {v:5.1f}%")

    # Run clean 3-set ablation x model benchmark
    experiments = [
        ('SetA_StrictContext__Dummy', SET_A_STRICT_CONTEXT, 'Dummy (Prior)'),
        ('SetA_StrictContext__LogReg', SET_A_STRICT_CONTEXT, 'Logistic Regression (OHE)'),
        ('SetA_StrictContext__LightGBM', SET_A_STRICT_CONTEXT, 'LightGBM (Native Cat)'),
        ('SetB_WithPolicy__LogReg', SET_B_WITH_POLICY, 'Logistic Regression (OHE)'),
        ('SetB_WithPolicy__LightGBM', SET_B_WITH_POLICY, 'LightGBM (Native Cat)'),
        ('SetB_WithPolicy__LightGBM_Reg', SET_B_WITH_POLICY, 'LightGBM (Reg d=3)'),
        ('SetB_WithPolicy__XGBoost', SET_B_WITH_POLICY, 'XGBoost (d=3 Native Cat)'),
        ('SetB_WithPolicy__CatBoost', SET_B_WITH_POLICY, 'CatBoost (Native Cat)'),
        ('SetC_WithProcess__LightGBM', SET_C_WITH_PROCESS, 'LightGBM (Native Cat)'),
    ]

    results = {}
    saved_oof = {}
    print(f"\n{'='*88}")
    print("  v3 LEAK-FREE 5-FOLD CV RESULTS  (target: TransportCO2e > 1.5x train-fold Econ median)")
    print(f"{'='*88}")
    for exp_key, cols, mname in experiments:
        r = run_cv_experiment(df, meta, cols, mname, n_splits=5)
        saved_oof[exp_key] = (r.pop('oof_y'), r.pop('oof_probs'))
        results[exp_key] = r
        print(f"  {exp_key:30s} | AUC={r['roc_auc']:.4f} | PR-AUC={r['pr_auc']:.4f} | "
              f"Brier={r['brier_score']:.4f} | P@10%={r['precision_top_10pct']:.3f} | "
              f"CO2@10%={r['excess_co2_captured_top_10pct']:5.1f}% | {r['train_time_s']:4.1f}s")

    # Slice error analysis on Set B LightGBM & Set A LightGBM
    y_a, p_a = saved_oof['SetA_StrictContext__LightGBM']
    y_b, p_b = saved_oof['SetB_WithPolicy__LightGBM']
    slices = {
        'SetA_by_Route_top6': _slice_audit(meta, y_a, p_a, 'Route', top_n=6),
        'SetB_by_Route_top6': _slice_audit(meta, y_b, p_b, 'Route', top_n=6),
        'SetB_by_BusinessUnit_top6': _slice_audit(meta, y_b, p_b, 'BusinessUnit', top_n=6),
    }

    # Paired fold-win check: LogReg vs every Set B tree model
    lr_folds = results['SetB_WithPolicy__LogReg']['fold_aucs']
    paired_fold_wins = {
        k: f"{sum(a > b for a, b in zip(lr_folds, results[k]['fold_aucs']))}/5"
        for k in ('SetB_WithPolicy__LightGBM', 'SetB_WithPolicy__LightGBM_Reg', 'SetB_WithPolicy__XGBoost', 'SetB_WithPolicy__CatBoost')
    }

    report = {
        'model_version': 'v3_excess_flight_emissions',
        'target_definition': f'Flight TransportCO2e > {EXCESS_MULTIPLIER}x route Economy Flight median (train-fold only)',
        'scope': {
            'n_flight_trips': int(len(df)),
            'n_economy_referenced_routes': int(meta['Route'].nunique()),
            'excluded_ground_and_non_econ_routes': int(len(trip_ext) - len(df)),
            'positive_rate_oof': round(float(y_b.mean()), 4),
        },
        'proxy_audit_oop_pct_by_mode': oop_by_mode,
        'feature_sets': {
            'SetA_StrictContext': SET_A_STRICT_CONTEXT,
            'SetB_WithPolicy': SET_B_WITH_POLICY,
            'SetC_WithProcess': SET_C_WITH_PROCESS,
        },
        'paired_fold_wins_logreg': paired_fold_wins,
        'results': results,
        'slices': slices,
        'known_limitations': [
            'OutOfPolicy is triggered heavily by Business/First Class (~47% vs 1.0% Economy) — Set B/C reflect reverse-causality/proxy lift, not pure pre-booking intent.',
            'Dataset has no employee history in the private test set and no calendar year across cohorts, so temporal validation is not meaningful here.',
            'Because Economy Flight baseline exists on only 14 routes, ground/car-only routes (10 routes) are excluded to avoid mixing car emissions against Train medians.',
            'Even inside Business Class, only ~54% exceed 1.5x route Economy median — threshold sensitivity (1.25x vs 1.5x vs 2.0x) should be reviewed before production alerting.',
            'Process-mining features in Set C occur post-submission/post-trip and cannot be used for live pre-booking blocking.',
        ],
    }

    out_path = os.path.join(base_dir, 'new proj sol', 'models', 'excess_metrics.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print(f"\n  [OK] Saved standalone v3 report -> {out_path}")
    return report


if __name__ == '__main__':
    default_base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    run_v3(default_base)
