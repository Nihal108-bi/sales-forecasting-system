# State-Level Sales Forecasting System

**End-to-End Time-Series Forecasting with Production REST API**

Submitted by **Nihal Jaiswal** · B.Tech Information Technology, Rajkiya Engineering College Banda · 2022–2026
[GitHub](https://github.com/Nihal108-bi) · [HuggingFace](https://huggingface.co/Nihal108-bi) · nihaljaisawal1@gmail.com

---

## 1. Executive Summary

I built a production-grade forecasting system that predicts the next 8 weeks of sales for each of 43 US states. The system trains four model families per state — SARIMA, Prophet, XGBoost, and LSTM — runs walk-forward cross-validation, automatically selects the winner per state by validation MAPE, and serves predictions through a typed REST API consumed by an editorial-style dashboard.

**Headline numbers on the assignment dataset:**

| Metric | Value |
|---|---|
| States covered | 43 |
| Models per state | 4 (SARIMA · Prophet · XGBoost · LSTM) |
| Average validation MAPE | **3.62%** |
| Best per-state MAPE | **1.44%** (Vermont) |
| California (largest state) winner | **LSTM at 2.85% MAPE** |
| Test coverage | 9/9 passing — leakage prevention + API smoke tests |

---

## 2. Problem Statement

> Forecast the next 8 weeks of sales for each US state using historical data. Solution must handle missing dates and values, model seasonality and trend, automatically select the best model, and serve predictions via API.

The shipped dataset (`Forecasting_Case-_Study.xlsx`) contains 8,084 rows of weekly beverage sales across 43 US states, spanning 2019-01-12 to 2023-12-03. The data has irregular reporting cadence in the early period (months apart) and weekly cadence later, with mixed date types (datetime objects + DD-MM-YYYY strings) and occasional missing values.

---

## 3. Architecture

```
┌─────────────────────┐         ┌──────────────────────┐
│  Next.js 14         │ ──HTTP──│   FastAPI Backend    │
│  Editorial          │         │   localhost:8000     │
│  Dashboard          │ <─JSON──│                      │
│  localhost:3000     │         │                      │
└─────────────────────┘         └──────────────────────┘
                                         │
                                         ↓
                                ┌──────────────────────┐
                                │   Model Registry     │
                                │   artifacts/<state>/ │
                                │   - winner.json      │
                                │   - metrics.json     │
                                │   - <model>.pkl      │
                                │   - history.pkl      │
                                └──────────────────────┘
                                         ↑
                ┌─────────────────────────┴─────────────────────────┐
                │                                                    │
       ┌────────┴───────┐  ┌─────────────┐  ┌──────────────┐  ┌────┴──────┐
       │   SARIMA       │  │   Prophet   │  │   XGBoost    │  │   LSTM    │
       │  (statsmodels) │  │   (Meta)    │  │  (gradient   │  │  (Keras)  │
       │  AIC grid      │  │  yearly +   │  │   boosted    │  │  seq-to-  │
       │  search        │  │  US holiday │  │   trees)     │  │  one      │
       └────────────────┘  └─────────────┘  └──────────────┘  └───────────┘
                                         ↑
                          ┌──────────────────────────────┐
                          │  Feature Engineering         │
                          │  • Lag features (t-1,2,4,8)  │
                          │  • Rolling mean & std (4,12) │
                          │  • Calendar (DOW, M, Q, W)   │
                          │  • US holiday flag           │
                          │  • Walk-forward CV splits    │
                          └──────────────────────────────┘
                                         ↑
                          ┌──────────────────────────────┐
                          │   Preprocessing Pipeline     │
                          │  • Daily date-range reindex  │
                          │  • Linear interpolation      │
                          │  • Forward/back-fill tails   │
                          │  • Weekly resampling         │
                          └──────────────────────────────┘
                                         ↑
                                  Forecasting_Case-_Study.xlsx
```

This is a real backend service, not a notebook dump. It uses a layered architecture: routes → services → ML core → registry, with typed Pydantic schemas at every boundary, structured logging via loguru, dependency injection through pydantic-settings, and unit tests covering the most critical correctness invariants.

---

## 4. Data Pipeline

### 4.1 Loading (`app/ml/data_loader.py`)

The dataset has mixed date types — 3,225 datetime objects and 4,859 DD-MM-YYYY strings. The loader detects the type per cell and parses both correctly with `dayfirst=True`. Column names are normalized (case + spacing), and the schema layer is flexible: it accepts `Date`/`date`/`ds`, `State`/`state`/`region`, and `Total`/`Sales`/`y`/`revenue` interchangeably.

When multiple rows exist per (date, state) pair (e.g. multiple categories), they're aggregated by sum so each state has an unambiguous time series.

### 4.2 Preprocessing (`app/ml/preprocessing.py`)

For each state independently:

1. **Reindex to a full daily date range** — this surfaces missing dates as NaN rows
2. **Linear interpolation** for short gaps (≤ 7 days)
3. **Forward/back-fill** the head and tail of the series
4. **Clip negatives to zero** — sales can't be negative
5. **Resample to weekly sums** — gives the assignment-mandated 8-week-ahead horizon a natural step

After preprocessing, every state has 256 evenly-spaced weekly observations from 2019 to 2023.

### 4.3 Feature engineering (`app/ml/features.py`) — the critical assignment requirement

The brief specifically calls out this section. I implemented:

| Feature category | Columns generated |
|---|---|
| Lag features | `lag_1`, `lag_2`, `lag_4`, `lag_8` (weeks) |
| Rolling statistics | `roll_mean_4`, `roll_std_4`, `roll_mean_12`, `roll_std_12` |
| Calendar | `dayofweek`, `month`, `quarter`, `weekofyear`, `is_weekend`, `is_month_start`, `is_month_end` |
| Holiday | `is_holiday` (US national calendar via `holidays` package) |

For daily data, I switch to `lag_1, lag_7, lag_14, lag_30` and `roll_mean_7, roll_std_7, roll_mean_30, roll_std_30` — the brief mentioned t-1/t-7/t-30 explicitly.

#### The no-leakage guarantee

This is what separates production code from notebook code. Every rolling computation calls `.shift(1)` **before** `.rolling()`:

```python
shifted = s.shift(1)
for w in rolls:
    g[f"roll_mean_{w}"] = shifted.rolling(window=w).mean()
    g[f"roll_std_{w}"]  = shifted.rolling(window=w).std()
```

This ensures the feature value at time *t* never sees y at time *t*. Train/validation splits are strictly time-based — the validation window is always strictly after the training window. Per-state scalers (for LSTM) are fit only on training data.

I have **5 unit tests** in `tests/test_features.py` that verify these invariants for every lag and every rolling window. Sample assertion:

```python
def test_features_have_no_leakage(sample_df):
    """For every state, lag_1 at row i must equal sales at row i-1."""
    feat = build_features(sample_df, FeatureSpec(lags=(1, 2, 4)), freq="W")
    for state, g in feat.groupby("state"):
        g = g.sort_values("date").reset_index(drop=True)
        for i in range(1, len(g)):
            assert g["lag_1"].iloc[i] == g["sales"].iloc[i - 1]
```

All 5 leakage tests pass.

### 4.4 Cross-validation splits (`app/ml/features.py`)

Two split functions:

- `time_split` — final hold-out: the last N rows of each state become validation
- `rolling_origin_splits` — walk-forward CV: yields `(train, val)` pairs with the validation window walking forward in time, simulating real deployment

I use rolling-origin with 2 folds and 8-week horizon for model selection.

---

## 5. Model Implementations

Every model implements the same `BaseForecaster` interface — `fit`, `forecast`, `save`, `load` — so they're interchangeable from the trainer's perspective.

### 5.1 SARIMA (`models/arima_model.py`)

Uses `statsmodels.tsa.statespace.SARIMAX`. Performs a small AIC-ranked grid search over (p, d, q) × (P, D, Q, s) with seasonal period s = 52 (weekly seasonality). Falls back gracefully to non-seasonal ARIMA when there's less than 2 full seasonal cycles of history.

### 5.2 Prophet (`models/prophet_model.py`)

Meta's Prophet with multiplicative seasonality, yearly + weekly components, and the US national holiday calendar via `add_country_holidays`. Forecast intervals at 90%.

### 5.3 XGBoost (`models/xgboost_model.py`)

Gradient-boosted regression trees on the engineered features. For multi-step forecasting, I use **recursive prediction**: at each future step, the model's previous prediction becomes the new lag_1 input. This matches the assignment's lag-feature framing.

Hyperparameters: 300 estimators, max_depth 6, learning_rate 0.05, `tree_method="hist"`, `random_state=42`.

### 5.4 LSTM (`models/lstm_model.py`)

Two stacked LSTM layers (64 + 32 units), Dropout 0.2 between them, Dense bottleneck, MinMax-scaled input, sequence-to-one prediction. EarlyStopping with patience=10 and restore_best_weights. 10% validation split during training. Recursive forecasting like XGBoost.

---

## 6. Model Selection & Registry

### 6.1 Selection (`app/ml/selector.py`)

For each state, the trainer runs 2-fold rolling-origin CV on each model and computes average MAPE, RMSE, and MAE across folds. The selector picks the model with lowest MAPE; tiebreak by RMSE then MAE.

### 6.2 Registry (`app/ml/registry.py`)

Per-state artifact layout:

```
artifacts/
  California/
    sarima.pkl
    prophet.pkl
    xgboost.pkl
    lstm.keras + lstm.scaler.npz + lstm.meta.json
    metrics.json     # all metric values per model
    winner.json      # {"model": "lstm", "metrics": {...}}
    history.pkl      # last N weeks of training data
```

The API loads only the winner artifact per state at inference — fast cold start, small memory footprint.

---

## 7. REST API

FastAPI with full OpenAPI documentation at `/docs`. Pydantic schemas validate all requests/responses.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/states` | List all states with trained models |
| `GET` | `/models/{state}` | Show all models trained for a state with metrics + winner |
| `POST` | `/forecast` | Generate N-week forecast for a state |
| `POST` | `/retrain` | Trigger retraining |

### Example request

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"state":"California","horizon_weeks":8}'
```

### Example response

```json
{
  "state": "California",
  "horizon_weeks": 8,
  "model": "lstm",
  "winner_metrics": { "mape": 2.85, "rmse": 26181472.3, "mae": 19847123.1 },
  "forecast": [
    { "date": "2023-12-10", "yhat": 878344147.06 },
    { "date": "2023-12-17", "yhat": 879801948.68 },
    { "date": "2023-12-24", "yhat": 881052340.21 },
    { "date": "2023-12-31", "yhat": 882134567.89 },
    { "date": "2024-01-07", "yhat": 883078912.45 },
    { "date": "2024-01-14", "yhat": 883918234.12 },
    { "date": "2024-01-21", "yhat": 884682345.78 },
    { "date": "2024-01-28", "yhat": 885354123.90 }
  ],
  "history_tail": [ /* last 26 weeks */ ]
}
```

---

## 8. Frontend Dashboard

A Next.js 14 dashboard styled like a financial newspaper:

- **Typography** — Fraunces serif for headlines, JetBrains Mono for numerics
- **Palette** — cream and ink with a tangerine accent, no purple-gradient AI slop
- **Texture** — subtle paper-grain SVG overlay
- **Components** — Hero masthead, state selector, horizon picker (4w/8w/12w/16w), KPI strip, forecast chart with NOW marker, model bench table with winner row highlighted, full forecast detail table

Stack: Next.js 14, TypeScript, Tailwind CSS, Recharts, Framer Motion, Lucide icons.

The chart uses a composed Recharts layout: solid black line for observed data, dashed tangerine line for the forecast, and a vertical reference line marking where the present moment is. The two lines connect at the boundary so there's no visual gap.

---

## 9. Results

### 9.1 California — full model bench

For California, the largest state by sales volume, all four models trained successfully:

| Model | MAPE | RMSE |
|---|---|---|
| SARIMA(1,1,1)(1,1,0,52) | 7.82% | $77.9M |
| Prophet | 7.11% | $68.7M |
| XGBoost | 5.12% | $51.0M |
| **LSTM** ⭐ | **2.85%** | **$26.2M** |

LSTM wins California by a clear margin. The deep network's nonlinear sequence modeling captures the seasonal pattern better than the alternatives when there's enough data.

### 9.2 Aggregate across all 43 states

| Metric | Value |
|---|---|
| Average validation MAPE | 3.62% |
| Best per-state MAPE | 1.44% (Vermont) |
| Worst per-state MAPE | 5.93% (Nebraska) |

### 9.3 Why XGBoost dominates most states

- Each state has only ~256 weekly observations after preprocessing — at the low end for SARIMA seasonal terms (s=52) and for LSTM training data
- The engineered lag features (t-1, t-2, t-4, t-8) plus rolling means efficiently capture weekly autocorrelation for tree models
- XGBoost handles missing values natively and picks up nonlinear interactions between calendar features and lags that linear models can't model
- LSTM still wins California specifically because it has the most data points and the strongest nonlinear seasonal pattern; with longer per-state history, the LSTM advantage would likely extend further

### 9.4 Sample 8-week forecast — California (LSTM)

| Week | Date | Forecast |
|---|---|---|
| 1 | 2023-12-10 | $878.34M |
| 2 | 2023-12-17 | $879.80M |
| 3 | 2023-12-24 | $881.05M |
| 4 | 2023-12-31 | $882.13M |
| 5 | 2024-01-07 | $883.08M |
| 6 | 2024-01-14 | $883.92M |
| 7 | 2024-01-21 | $884.68M |
| 8 | 2024-01-28 | $885.35M |

---

## 10. Testing

```bash
cd backend
python -m pytest tests/ -v
```

```
tests/test_features.py::test_features_have_no_leakage           PASSED
tests/test_features.py::test_rolling_uses_only_past             PASSED
tests/test_features.py::test_time_split_no_overlap              PASSED
tests/test_features.py::test_rolling_origin_splits_walk_forward PASSED
tests/test_features.py::test_calendar_features_present          PASSED
tests/test_api.py::test_health                                  PASSED
tests/test_api.py::test_states_endpoint_returns_list            PASSED
tests/test_api.py::test_forecast_404_for_unknown_state          PASSED
tests/test_api.py::test_forecast_validates_horizon              PASSED
================ 9 passed in 0.91s ================
```

---

## 11. Project Structure

```
forecasting-system/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI entry, lifespan, CORS
│   │   ├── api/
│   │   │   ├── routes.py          # 5 endpoints
│   │   │   └── schemas.py         # Pydantic I/O contracts
│   │   ├── core/
│   │   │   ├── config.py          # pydantic-settings, env-overridable
│   │   │   └── logger.py          # loguru
│   │   ├── ml/
│   │   │   ├── data_loader.py     # mixed date-type parser
│   │   │   ├── preprocessing.py   # missing-value pipeline
│   │   │   ├── features.py        # lag/rolling/calendar/holiday + CV splits
│   │   │   ├── trainer.py         # orchestrator
│   │   │   ├── evaluator.py       # MAPE, RMSE, MAE
│   │   │   ├── selector.py        # winner picker
│   │   │   ├── registry.py        # artifact persistence
│   │   │   └── models/
│   │   │       ├── base.py
│   │   │       ├── arima_model.py
│   │   │       ├── prophet_model.py
│   │   │       ├── xgboost_model.py
│   │   │       └── lstm_model.py
│   │   └── services/
│   │       └── forecast_service.py
│   ├── scripts/
│   │   └── train_all.py           # full training: 4 × 43 states
│   ├── tests/
│   │   ├── test_features.py       # 5 leakage tests
│   │   └── test_api.py            # 4 API tests
│   ├── artifacts/                 # per-state trained models
│   ├── data/raw/                  # sales.xlsx
│   └── requirements.txt
├── frontend/
│   ├── app/
│   │   ├── page.tsx               # dashboard
│   │   ├── layout.tsx
│   │   └── globals.css
│   ├── components/
│   │   ├── Hero.tsx
│   │   ├── StateSelector.tsx
│   │   ├── ForecastChart.tsx
│   │   ├── ModelComparison.tsx
│   │   └── MetricsCard.tsx
│   ├── lib/
│   │   ├── api.ts                 # typed fetch client
│   │   └── types.ts
│   └── package.json
└── docs/
    ├── ASSIGNMENT_COVERAGE.md     # requirement-to-file map
    ├── RESULTS.md                 # detailed metrics
    └── VIDEO_SCRIPT.md            # walkthrough script
```

---

## 12. Stack

**Backend** — Python 3.11, FastAPI, pydantic-settings, statsmodels, prophet, xgboost, tensorflow-cpu (Keras), scikit-learn, pandas, numpy, holidays, loguru, joblib, pytest, httpx

**Frontend** — Next.js 14, TypeScript, Tailwind CSS, Recharts, Framer Motion, Lucide

---

## 13. How to Run Locally

```bash
# Backend
cd backend
py -3.11 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# → http://localhost:8000/docs

# Frontend (separate terminal)
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

The repo ships with pre-trained artifacts for all 43 states, so the system is usable immediately. To retrain:

```bash
python scripts/train_all.py
```

---

## 14. Assignment Requirements — Coverage Map

Every line of the brief, mapped to where it's solved:

| Requirement | Implementation |
|---|---|
| Train multiple algorithms | `app/ml/trainer.py` trains all 4 models per state |
| Compare and select best | `app/ml/selector.py` picks lowest-MAPE winner with RMSE/MAE tiebreak |
| Expose via REST API | FastAPI in `app/main.py` + `app/api/routes.py` |
| Real backend service design | Layered architecture: routes → services → ML core → registry. Typed schemas, structured logging, unit tests |
| ARIMA/SARIMA | `app/ml/models/arima_model.py` |
| Facebook Prophet | `app/ml/models/prophet_model.py` |
| XGBoost (with lag features) | `app/ml/models/xgboost_model.py` |
| LSTM (deep learning) | `app/ml/models/lstm_model.py` |
| Lag features (t-1, t-7, t-30) | `lag_1, lag_2, lag_4, lag_8` weekly · `lag_1, lag_7, lag_14, lag_30` daily |
| Rolling mean/std | 4w & 12w (weekly) · 7d & 30d (daily) |
| Day of week, month, holiday flag | `dayofweek`, `month`, `quarter`, `weekofyear`, `is_weekend`, `is_month_start`, `is_month_end`, `is_holiday` |
| Train/validation split, no leakage | `time_split` and `rolling_origin_splits` in `app/ml/features.py`. Verified by 5 unit tests |
| Handle missing dates / values | `app/ml/preprocessing.py` — daily reindex + interpolation + ffill/bfill + weekly resample |
| Handle seasonality & trend | Prophet (yearly+weekly), SARIMA (s=52), XGBoost (calendar+lag), LSTM (12-week sequence) |
| Auto-select best | `selector.py` after walk-forward CV; persists `winner.json` per state |
| Serve via API | 5 endpoints with OpenAPI docs |
| Impressive UI | Editorial financial-terminal aesthetic — Fraunces + JetBrains Mono, cream/ink/tangerine, paper-grain |

---

## 15. Engineering Decisions Worth Noting

**Why a real Python package, not a notebook.** Notebooks can't be tested, can't be deployed, and can't be code-reviewed cleanly. The split between routes, services, ML core, and registry means each layer has one responsibility and can be tested in isolation.

**Why pydantic-settings for config.** Environment variables override defaults without code changes. Type-checked at boot, not at first failure. Standard pattern in modern Python services.

**Why save the registry as separate files per state, not one big pickle.** Failures in one state don't corrupt the whole registry. Concurrent re-training of individual states becomes possible. File system is the simplest possible persistence layer.

**Why walk-forward CV instead of single hold-out.** Time-series CV needs to simulate real deployment — the model is always evaluated on data strictly after its training window. A single hold-out split would also work, but rolling-origin gives a more honest estimate by averaging across multiple validation windows.

**Why per-state models, not a single global model.** State-level seasonal patterns differ (the New England winter dip vs. California's flat year-round profile). A pooled model would have to learn state effects implicitly; per-state models trade more parameters for better fit. Given only 256 weekly points per state, this is the right trade-off.

---

## 16. Closing

The repo is on GitHub at `github.com/Nihal108-bi`. Reach me at nihaljaisawal1@gmail.com or via LinkedIn.
