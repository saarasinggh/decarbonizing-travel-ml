# Decarbonizing Corporate Travel — ML & Process Mining

End-to-end analytics, workflow mining, and leak-free machine learning pipeline identifying emissions drivers, infeasible travel records, rail-substitution savings, and **excess flight CO2e** across **87K+ corporate trips** and **895K+ event logs**.

## Key Findings *(Verified on 65,289 Labelled Trips)*
- **Footprint:** **178.1M kg CO2e** across **$140.5M** travel spend; flights account for **83.9%** of emissions.
- **Policy impact:** Out-of-policy trips average **+43.5%** higher CO2e per trip.
- **Workflow bottlenecks:** **35 process variants** (only **53.0%** follow standard path `V1`), with a **29.6-hour** median booking-to-submission lag.
- **Data quality catch:** **5.65%** of records are physically infeasible cross-ocean ground trips (flagged via continent sanity filter).
- **Modal shift:** Across **14 routes** with both flights and trains (**9** cheaper and cleaner), feasible same-continent flight-to-rail substitution projects **5.78M kg CO2e** and **$150.6K** in savings.

## Modeling Approach & Results *(Leak-Free 5-Fold Stratified CV)*

All encoders, imputers, and route baseline medians are fit **strictly inside each training fold** (no `concat([train, test])` leakage; mode-revealing events excluded from `NonModeStepCount`).

### 1. Excess Flight Emissions Model (`src/excess_emissions_model.py`)
Predicts whether a flight emits **`> 1.5x` the route's Economy Flight median `TransportCO2e`** across **36,551 flights / 14 Economy-referenced routes** (`23.7%` positive rate) — dropping mode, cabin class, `NetCosts`, and `Hotel_CO2e` to eliminate formula reconstruction.

| Feature Set / Model | ROC-AUC | PR-AUC | Brier | P@10% | Excess CO2e Captured @ Top 10% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Set A** *(strict context, no `OutOfPolicy`)* — Dummy | 0.4982 | 0.2363 | 0.1809 | 0.234 | 9.8% |
| **Set A** — Logistic Regression (OHE) | 0.6542 | 0.3446 | 0.1706 | 0.396 | 11.5% |
| **Set A** — **LightGBM (Native Cat)** | **0.6608** | **0.3545** | **0.1702** | **0.405** | **14.3%** |
| **Set B** *(+ `OutOfPolicy` & booking lag)* — **LogReg (OHE)** | **0.7849** | **0.6775** | **0.1120** | 0.940 | **40.1%** |
| **Set B** — LightGBM *(reg, depth=3)* | 0.7830 | 0.6768 | **0.1120** | 0.944 | 38.9% |
| **Set B** — XGBoost *(depth=3, native cat)* | 0.7815 | 0.6764 | 0.1121 | 0.943 | 38.9% |
| **Set B** — CatBoost *(native cat)* | 0.7803 | 0.6748 | 0.1124 | **0.947** | 38.7% |
| **Set C** *(+ post-submission process logs)* — LightGBM | 0.7760 | 0.6696 | 0.1132 | 0.943 | 39.2% |

- **Occam's razor:** Logistic Regression edged out every tree model on **4/5 folds** (`Set B`), with tied Brier calibration (`0.1120`) vs. regularized LightGBM.
- **Proxy audit:** `OutOfPolicy = 'Yes'` fires on **47.6%** of Business Class flights vs. **1.0%** of Economy — explaining the `+0.124` AUC jump from Set A to Set B (kept separate for honesty).

### 2. Full `HighCarbon` Benchmark & Ablation (`src/models_benchmark.py`)
- Full pre-booking model (17 features incl. route + cabin): **0.9993 ROC-AUC** (`0.9981 PR-AUC`, `0.0061 Brier`). Replacing `LabelEncoder` with `OneHotEncoder` raised Logistic Regression from `0.9224` → **`0.9990` AUC**. *(Note: `HighCarbon` is top-25% `TotalCO2e`, so route + cabin largely reconstructs the target formula.)*
- Behavioral-only ablation (no route/cabin, no mode-revealing events): **`0.6726` ROC-AUC** (CatBoost) / **`0.6722`** (tuned LightGBM).

## Repository Structure
```text
├── app.py                           # Interactive Streamlit executive dashboard
├── src/
│   ├── data_preprocessing.py        # Leak-free feature engineering & SafeOrdinalEncoder
│   ├── sustainability_analytics.py  # Emissions, policy, process-mining & rail-swap analytics
│   ├── models_benchmark.py          # Full HighCarbon 5-fold CV benchmark & ablation
│   └── excess_emissions_model.py    # Excess flight CO2e model, proxy & slice audit
├── models/
│   ├── benchmark_metrics.json       # Verified CV & ablation metrics
│   ├── excess_metrics.json          # Verified excess-emissions CV, fold wins & slices
│   ├── route_benchmarks.json        # Historical route/mode benchmarks for dashboard
│   └── model_artifacts.joblib       # Trained production pre-booking ensemble
├── submission.csv                   # 21,764 unlabelled test predictions (0 NaNs)
├── requirements.txt
└── README.md
```

## Run Locally
1. Place the raw challenge CSVs under `ps/Public Dataset/` and `ps/Private dataset/` (either inside this folder or one directory up — auto-detected by `app.py`).
2. Install dependencies and launch:
```bash
pip install -r requirements.txt
streamlit run app.py
```
3. Re-run pipelines:
```bash
python src/models_benchmark.py
python src/excess_emissions_model.py
```

## Known Limitations
- **Dataset scope:** Educational/synthetic corporate travel dataset; raw CSVs are excluded from Git.
- **Reverse-causality proxy:** `OutOfPolicy` strongly correlates with cabin upgrades (`47.6%` Business vs. `1.0%` Economy), so `Set B/C` serve as flag-and-review signals rather than pure pre-booking intent.
- **Route baseline coverage:** Only **14 routes** have Economy Flight data; 10 car-only routes are excluded from the excess-flight model to avoid mixing car emissions against Train medians.
- **Within-route lift:** `Set A` reaches `0.661` AUC overall vs. `0.595–0.628` *within* individual routes (part of the lift comes from route base rates).
- **No multi-year cohort / employee test ID:** Temporal splits and employee-history features are unavailable on the private test set.
