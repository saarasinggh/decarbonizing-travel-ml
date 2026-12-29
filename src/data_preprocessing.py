"""
Upgraded Leakage-Free Feature Pipeline — Decarbonizing Business Travel
Separates features cleanly by WHEN they are known (zero silent leakage!):
  1. TRANSPORT_ROUTE_FEATURES (T+R): Mode, cabin class, route, continent
  2. PREBOOKING_BEHAVIOR_FEATURES (I+M_pre): Known at booking/request time
  3. PROCESS_AUDIT_FEATURES (M_proc): Event-log / post-submission / post-trip signals
     (EXCLUDES mode-revealing events like Take Flight / Pickup Rental / Take Train!)

Encoding fix:
  - NO fit on concat([train, test])! Encoders and imputers fit strictly on train folds.
  - Native categorical dtype helper for LightGBM/CatBoost + safe unseen-category handling.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

CONTINENT_MAP = {
    'US': 'North America', 'CA': 'North America', 'MX': 'North America',
    'DE': 'Europe', 'ES': 'Europe', 'FR': 'Europe', 'GB': 'Europe', 'IT': 'Europe',
    'NL': 'Europe', 'PT': 'Europe', 'RU': 'Europe', 'TR': 'Europe',
    'CN': 'Asia', 'JP': 'Asia', 'IN': 'Asia', 'SG': 'Asia',
    'AU': 'Oceania', 'NZ': 'Oceania', 'BR': 'South America', 'AR': 'South America', 'ZA': 'Africa'
}

# Events that directly expose transport mode — NEVER use in behavioral-only ablation!
MODE_REVEALING_EVENTS = {
    'Take Departure Flight', 'Take Return Flight',
    'Pickup Rental', 'Return Rental',
    'Take Departure Train', 'Take Return Train',
    'Flight Change', 'Flight Delay', 'Flight Cancellation', 'Missed Flight',
    'Train Change', 'Train Delay', 'Train Cancellation', 'Missed Train',
    'Vehicle Change', 'Rental Cancellation', 'Missed Pickup',
}

REWORK_EDIT_EVENTS = {
    'Itinerary Edit', 'Hotel Change', 'Expense Request Edit',
    'Trip Extension', 'Mode of Transportation Change', 'Ticket Reissued',
}

# ── Feature Groups ─────────────────────────────────────────────────────────────
TRANSPORT_ROUTE_FEATURES = [
    'ShippingTypeDescription',
    'IsPremiumFlight',
    'IsTrain',
    'IsIntercontinental',
    'Route',
    'DepContinent',
]

# Strictly comparable to the old 7-feature I+M ablation baseline
OLD_IM_FEATURES = [
    'HotelNights',
    'LogNetCosts',
    'OutOfPolicyFlag',
    'Purpose',
    'BusinessUnit',
    'BookingToSubmitHours',
    'DaysPreapproved',
]

# Genuinely known at booking/submission time (safe for live pre-booking screener)
PREBOOKING_BEHAVIOR_NO_COST = [
    'HotelNights',
    'OutOfPolicyFlag',
    'Purpose',
    'BusinessUnit',
    'BookingToSubmitHours',
    'DaysPreapproved',
    'SubmitMonth',
    'SubmitDayOfWeek',
    'SubmitHour',
    'IsWeekendSubmit',
]

# Process-mining & post-submission / post-trip audit signals (NO mode-revealing events!)
PROCESS_AUDIT_FEATURES = [
    'SubmitToApprovalHours',
    'NonModeStepCount',       # excludes Flight/Train/Rental events to prevent mode leak
    'OutOfOrderFlag',         # timestamp regressed vs previous StepOrder
    'NumReworkOrEdits',       # edits/changes/extensions count
    'HasReworkOrEdit',
    'ExpenseDeniedFlag',      # any 'Expense Request Denied' event
    'ExpenseDenialReason',    # categorical denial reason ('None' if missing)
    'ExpenseReimbReason',     # categorical reimbursement reason ('None' if missing)
    'ProcessCode',            # workflow variant ID (35 variants)
    'IsStandardVariant',      # ProcessCode == 'V1'
    'ExtensionLength',        # 0 if no extension
    'HasTripExtension',
]

# Full live pre-booking feature set used by the Streamlit screener
PREBOOKING_FULL_FEATURES = (
    TRANSPORT_ROUTE_FEATURES
    + PREBOOKING_BEHAVIOR_NO_COST
    + ['LogNetCosts']
)

# Backwards-compatible alias for older imports
TRIM_FEATURES = PREBOOKING_FULL_FEATURES

CATEGORICAL_COLS = [
    'ShippingTypeDescription', 'Route', 'DepContinent',
    'Purpose', 'BusinessUnit',
    'ExpenseDenialReason', 'ExpenseReimbReason', 'ProcessCode',
]

PROHIBITED = [
    'Departure_CO2e', 'Return_CO2e', 'Hotel_CO2e',
    'Spend_CO2e', 'TotalCO2e', 'HighCarbon',
]


def load_raw_data(base_dir: str):
    pub_dir = os.path.join(base_dir, 'ps', 'Public Dataset')
    priv_dir = os.path.join(base_dir, 'ps', 'Private dataset')
    pub_trip = pd.read_csv(os.path.join(pub_dir, 'public_trip_data.csv'))
    pub_attr = pd.read_csv(os.path.join(pub_dir, 'public_trip_event_attributes.csv'))
    pub_log = pd.read_csv(os.path.join(pub_dir, 'public_trip_event_log.csv'))
    priv_trip = pd.read_csv(os.path.join(priv_dir, 'private_trip_data.csv'))
    priv_attr = pd.read_csv(os.path.join(priv_dir, 'private_trip_event_attributes.csv'))
    priv_log = pd.read_csv(os.path.join(priv_dir, 'private_trip_event_log.csv'))
    return pub_trip, pub_attr, pub_log, priv_trip, priv_attr, priv_log


def _parse_timestamps(log: pd.DataFrame) -> pd.DataFrame:
    """Fast vectorized timestamp parsing handling both '-' and '/' variants."""
    ts = log['EventTimestamp'].astype(str).str.replace('-', '/', regex=False)
    ts = ts.mask(ts.str.len() == 16, ts + ':00')
    log['EventTimestamp'] = pd.to_datetime(ts, format='%m/%d/%Y %H:%M:%S', errors='coerce')
    return log


def extract_event_log_features(df_log: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts rich process-mining & seasonality features per TripID WITHOUT
    imputing medians here (imputation happens strictly inside train folds!).
    Excludes mode-revealing events from NonModeStepCount to avoid leaking mode.
    """
    log = _parse_timestamps(df_log.copy()).sort_values(['TripID', 'StepOrder'])

    # Milestone timestamps
    book_ts = (
        log[log['EventName'] == 'Book Mode of Transportation']
        .groupby('TripID')['EventTimestamp'].first()
    )
    sub_ts = (
        log[log['EventName'] == 'Submit Travel Request']
        .groupby('TripID')['EventTimestamp'].first()
    )
    app_ts = (
        log[log['EventName'] == 'Travel Request Approved']
        .groupby('TripID')['EventTimestamp'].first()
    )

    feats = pd.DataFrame(index=log['TripID'].unique())
    feats.index.name = 'TripID'

    # Time lags (leave NaN for train-only median imputation!)
    feats['BookingToSubmitHours'] = ((sub_ts - book_ts).dt.total_seconds() / 3600.0).clip(lower=0)
    feats['SubmitToApprovalHours'] = ((app_ts - sub_ts).dt.total_seconds() / 3600.0).clip(lower=0)

    # Seasonality from Submit Travel Request timestamp (known at submission!)
    feats['SubmitMonth'] = sub_ts.dt.month
    feats['SubmitDayOfWeek'] = sub_ts.dt.dayofweek
    feats['SubmitHour'] = sub_ts.dt.hour
    feats['IsWeekendSubmit'] = (sub_ts.dt.dayofweek >= 5).astype(float)

    # Out-of-order conformance check (timestamp regresses relative to previous step)
    same_trip = log['TripID'] == log['TripID'].shift(1)
    went_back = log['EventTimestamp'] < log['EventTimestamp'].shift(1)
    ooo_trips = set(log.loc[same_trip & went_back, 'TripID'].unique())
    feats['OutOfOrderFlag'] = feats.index.isin(ooo_trips).astype(float)

    # Non-mode step count (avoids leaking Flight vs Train vs Rental step count)
    non_mode_log = log[~log['EventName'].isin(MODE_REVEALING_EVENTS)]
    feats['NonModeStepCount'] = non_mode_log.groupby('TripID').size().reindex(feats.index).fillna(0)

    # Rework / edits / denials
    rework_log = log[log['EventName'].isin(REWORK_EDIT_EVENTS)]
    feats['NumReworkOrEdits'] = rework_log.groupby('TripID').size().reindex(feats.index).fillna(0)
    feats['HasReworkOrEdit'] = (feats['NumReworkOrEdits'] > 0).astype(float)

    denied_trips = set(log.loc[log['EventName'] == 'Expense Request Denied', 'TripID'].unique())
    feats['ExpenseDeniedFlag'] = feats.index.isin(denied_trips).astype(float)

    return feats.reset_index()


def build_features(
    df_trip: pd.DataFrame,
    df_attr: pd.DataFrame,
    df_log: pd.DataFrame,
    is_training: bool = True,
) -> pd.DataFrame:
    """
    Assembles all non-prohibited feature groups (keeps NaNs in numeric lags for
    strict in-fold median imputation — ZERO train/test leakage!).
    """
    trip = df_trip.copy()
    attr = df_attr.copy()

    # Ensure no target/CO2e leakage columns slip in
    keep_cols = [c for c in trip.columns if c not in PROHIBITED or (is_training and c == 'HighCarbon')]
    trip = trip[keep_cols]

    # T — Transport
    desc = trip['ShippingTypeDescription'].astype(str)
    trip['IsPremiumFlight'] = desc.isin(['Business Class Flight', 'First Class Flight']).astype(float)
    trip['IsTrain'] = (desc == 'Train').astype(float)

    # R — Route
    trip['Route'] = trip['DepartureLocationCity'].astype(str) + ' -> ' + trip['ArrivalLocationCity'].astype(str)
    trip['DepContinent'] = trip['DepartureLocationCountry'].map(CONTINENT_MAP).fillna('Other')
    arr_cont = trip['ArrivalLocationCountry'].map(CONTINENT_MAP).fillna('Other')
    trip['IsIntercontinental'] = (trip['DepContinent'] != arr_cont).astype(float)

    # I — Intensity
    trip['HotelNights'] = pd.to_numeric(trip['HotelNights'], errors='coerce').fillna(0.0)
    trip['LogNetCosts'] = np.log1p(pd.to_numeric(trip['NetCosts'], errors='coerce').clip(lower=0).fillna(0.0))

    # M — Policy & Attributes
    trip['OutOfPolicyFlag'] = (trip['OutOfPolicy'] == 'Yes').astype(float)
    attr_keep = pd.DataFrame({
        'TripID': attr['TripID'],
        'DaysPreapproved': pd.to_numeric(attr['DaysPreapproved'], errors='coerce').fillna(0.0),
        'ProcessCode': attr['ProcessCode'].fillna('Unknown').astype(str),
        'IsStandardVariant': (attr['ProcessCode'].astype(str) == 'V1').astype(float),
        'ExpenseDenialReason': attr['ExpenseDenialReason'].fillna('None').astype(str),
        'ExpenseReimbReason': attr['ExpenseReimbursementReason'].fillna('None').astype(str),
        'ExtensionLength': pd.to_numeric(attr['ExtensionLength'], errors='coerce').fillna(0.0),
        'HasTripExtension': attr['ExtensionLength'].notna().astype(float),
    })
    trip = trip.merge(attr_keep, on='TripID', how='left')

    # Process-mining + seasonality features from event log
    log_feats = extract_event_log_features(df_log)
    trip = trip.merge(log_feats, on='TripID', how='left')

    # Normalize categorical strings cleanly (never leak unseen categories via test)
    for col in CATEGORICAL_COLS:
        if col in trip.columns:
            trip[col] = trip[col].fillna('Unknown').astype(str)

    # Final column selection
    all_feat_cols = list(dict.fromkeys(
        TRANSPORT_ROUTE_FEATURES
        + OLD_IM_FEATURES
        + PREBOOKING_BEHAVIOR_NO_COST
        + PROCESS_AUDIT_FEATURES
    ))
    cols = ['TripID'] + all_feat_cols
    if is_training:
        cols.append('HighCarbon')

    result = trip[cols].copy()
    # Hard leakage assertion
    leaked = [c for c in PROHIBITED if c in result.columns and not (is_training and c == 'HighCarbon')]
    assert not leaked, f"LEAKAGE DETECTED: {leaked}"
    return result


class SafeOrdinalEncoder:
    """
    Fit-on-TRAIN-only ordinal encoder compatible with dashboard `.classes_` & `.transform()`.
    Maps unseen categories safely to -1 (never crashes, never leaks test vocabulary!).
    """
    def __init__(self) -> None:
        self.classes_: np.ndarray = np.array([], dtype=object)
        self._mapping: dict[str, int] = {}

    def fit(self, values: pd.Series) -> 'SafeOrdinalEncoder':
        uniq = sorted(values.fillna('Unknown').astype(str).unique().tolist())
        self.classes_ = np.array(uniq, dtype=object)
        self._mapping = {k: i for i, k in enumerate(uniq)}
        return self

    def transform(self, values) -> np.ndarray:
        arr = [str(v) if pd.notna(v) else 'Unknown' for v in values]
        return np.array([self._mapping.get(v, -1) for v in arr], dtype=np.int64)


def fit_transform_fold(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    mode: str = 'ordinal',
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, SafeOrdinalEncoder], dict[str, float]]:
    """
    Strictly fits numeric medians AND categorical encoders on X_tr ONLY,
    then transforms both X_tr and X_va.
    mode='ordinal' -> integer codes (-1 for unseen)
    mode='category' -> pandas 'category' dtype (native categorical splits for LGBM/CatBoost!)
    """
    tr = X_tr.copy()
    va = X_va.copy()

    # 1. Train-only median imputation
    medians: dict[str, float] = {}
    for col in num_cols:
        med = float(tr[col].median()) if tr[col].notna().any() else 0.0
        medians[col] = med
        tr[col] = tr[col].fillna(med).astype(float)
        va[col] = va[col].fillna(med).astype(float)

    # 2. Train-only categorical encoding
    encoders: dict[str, SafeOrdinalEncoder] = {}
    for col in cat_cols:
        if mode == 'ordinal':
            enc = SafeOrdinalEncoder().fit(tr[col])
            tr[col] = enc.transform(tr[col]).astype(float)
            va[col] = enc.transform(va[col]).astype(float)
            encoders[col] = enc
        elif mode == 'category':
            cats = sorted(tr[col].fillna('Unknown').astype(str).unique().tolist())
            tr[col] = pd.Categorical(tr[col].fillna('Unknown').astype(str), categories=cats)
            va[col] = pd.Categorical(va[col].fillna('Unknown').astype(str), categories=cats)
        elif mode == 'str':
            tr[col] = tr[col].fillna('Unknown').astype(str)
            va[col] = va[col].fillna('Unknown').astype(str)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return tr, va, encoders, medians
