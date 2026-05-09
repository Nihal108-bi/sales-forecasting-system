# State-Level Sales Forecasting System

> A production-style sales forecasting platform that trains multiple time-series models per state, selects the best model by validation accuracy, and serves forecasts through a FastAPI backend and a Next.js dashboard.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![Next.js 14](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org/)
[![Tests](https://img.shields.io/badge/tests-9%2F9_passing-green.svg)](#testing)

## Why This Project Stands Out

This is not a notebook-only forecasting experiment. It is an end-to-end ML application with a clean backend, reusable training pipeline, persisted model artifacts, typed API contracts, tests, and a recruiter-friendly dashboard.

| Area | What it demonstrates |
|---|---|
| Machine learning | SARIMA, Prophet, XGBoost, and LSTM trained and compared per state |
| Time-series rigor | Rolling-origin validation, strict time splits, leakage-safe features |
| Backend engineering | FastAPI service, Pydantic schemas, layered service and registry design |
| Production readiness | Saved artifacts, structured logging, config management, tests |
| Frontend delivery | Next.js dashboard with state selection, forecast chart, metrics, and model comparison |
| Business value | 8-week sales forecasts with interpretable MAPE, RMSE, and MAE metrics |

## System Architecture

```mermaid
flowchart LR
    A[Raw sales dataset<br/>Excel or CSV] --> B[Data loader<br/>schema normalization]
    B --> C[Preprocessing<br/>weekly resampling and imputation]
    C --> D[Feature engineering<br/>lags, rolling stats, calendar, holidays]
    D --> E[Model training<br/>SARIMA, Prophet, XGBoost, LSTM]
    E --> F[Rolling-origin validation<br/>MAPE, RMSE, MAE]
    F --> G[Model selector<br/>best per-state winner]
    G --> H[Artifact registry<br/>models, metrics, history]
    H --> I[FastAPI service<br/>forecast and catalog endpoints]
    I --> J[Next.js dashboard<br/>interactive forecasts]

    K[Pytest suite] --> D
    K --> I
```

## Core Capabilities

| Requirement | Implementation |
|---|---|
| Forecast per state | Generates configurable 1 to 52 week forecasts, defaulting to 8 weeks |
| Multiple models | SARIMA, Prophet, XGBoost with engineered features, and LSTM |
| Automatic winner selection | Lowest validation MAPE wins, with RMSE and MAE as tie-breakers |
| Missing data handling | Date normalization, weekly resampling, interpolation, forward fill, and backward fill |
| Seasonality and trend | SARIMA seasonal terms, Prophet seasonality, calendar features, lags, rolling windows |
| No data leakage | Lag and rolling features use past values only; scalers fit on training splits |
| API-first delivery | Typed REST endpoints with OpenAPI docs at `/docs` |

## Results

Trained on the supplied assignment dataset:

| Metric | Value |
|---|---|
| Raw rows | 8,084 |
| States | 43 |
| Weekly observations per state after preprocessing | 256 |
| Average MAPE across all states | 3.62% |
| Best state MAPE | 1.44% on Vermont |
| Worst state MAPE | 5.93% on Nebraska |

California full model benchmark:

| Model | MAPE | RMSE |
|---|---:|---:|
| SARIMA | 7.82% | $77.9M |
| Prophet | 7.11% | $68.7M |
| XGBoost | 5.12% | $51.0M |
| LSTM | 2.85% | $26.2M |

See [docs/RESULTS.md](docs/RESULTS.md) for the detailed training summary.

## Tech Stack

| Layer | Tools |
|---|---|
| Backend API | Python 3.11, FastAPI, Pydantic, Uvicorn |
| ML and data | pandas, NumPy, scikit-learn, statsmodels, Prophet, XGBoost, TensorFlow CPU |
| Model storage | joblib, JSON metrics, per-state artifact registry |
| Frontend | Next.js 14, TypeScript, Tailwind CSS, Recharts, Framer Motion, Lucide |
| Testing | pytest, FastAPI TestClient |

## Quickstart

### Requirements

- Python 3.11
- Node.js 18+
- The assignment dataset placed at `backend/data/raw/sales.xlsx`

TensorFlow 2.17 is pinned for the LSTM model, so Python 3.11 is recommended.

### 1. Run the Backend

```bash
cd backend
py -3.11 -m venv .venv

# Windows
.venv\Scripts\activate

# macOS or Linux
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open the API docs:

```text
http://localhost:8000/docs
```

### 2. Run the Frontend

```bash
cd frontend
npm install
npm run dev
```

Open the dashboard:

```text
http://localhost:3000
```

## Training Options

The repository includes trained artifacts for all 43 states. If you need to regenerate them:

```bash
cd backend

# Fast path: XGBoost for every state, about 2 minutes
python scripts/train_fast.py

# Full path: all 4 model families for every state, about 120 minutes
python scripts/train_all.py
```

Recommended demo flow:

```bash
python scripts/train_fast.py
python -c "import sys; sys.path.insert(0,'.'); from app.ml.data_loader import load_raw; from app.ml.preprocessing import preprocess; from app.ml.trainer import train_one_state; df = preprocess(load_raw()); g = df[df.state=='California'].reset_index(drop=True); train_one_state('California', g, 8, 2)"
```

This keeps every state forecastable while showing a full SARIMA, Prophet, XGBoost, and LSTM comparison for California.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check service status |
| `GET` | `/states` | List states with trained models |
| `GET` | `/models/{state}` | Return all model metrics and the selected winner |
| `POST` | `/forecast` | Generate a forecast for a state |
| `POST` | `/retrain` | Retrain models from the raw dataset |

Example forecast request:

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d "{\"state\":\"California\",\"horizon_weeks\":8}"
```

## Feature Engineering

Implemented in `backend/app/ml/features.py`:

- Lag features: `lag_1`, `lag_2`, `lag_4`, `lag_8`
- Rolling statistics: 4-week and 12-week mean and standard deviation
- Calendar features: day of week, month, quarter, week of year, weekend, month start, month end
- Holiday signal: US national holiday flag
- Leakage prevention: rolling windows call `.shift(1)` before aggregation

These guarantees are covered by dedicated tests in `backend/tests/test_features.py`.

## Model Selection

For each state:

1. Preprocess the state sales series into a regular weekly time series.
2. Train and validate available model families with rolling-origin splits.
3. Compare MAPE, RMSE, and MAE.
4. Persist the winning model, metrics, and state history under `backend/artifacts/`.
5. Load only the winning model during API inference.

## Testing

```bash
cd backend
python -m pytest tests/ -v
```

Current coverage:

- 5 feature-engineering tests focused on leakage prevention
- 4 API smoke tests for health, state listing, validation, and 404 behavior
- 9 total tests passing

## Project Layout

```text
forecasting-system/
|-- backend/
|   |-- app/
|   |   |-- main.py              # FastAPI application entry
|   |   |-- api/                 # routes and Pydantic schemas
|   |   |-- core/                # settings and logging
|   |   |-- ml/
|   |   |   |-- data_loader.py   # Excel/CSV loading and schema normalization
|   |   |   |-- preprocessing.py # weekly resampling and imputation
|   |   |   |-- features.py      # lag, rolling, calendar, holiday features
|   |   |   |-- evaluator.py     # validation metrics
|   |   |   |-- selector.py      # best-model selection
|   |   |   |-- trainer.py       # training orchestration
|   |   |   |-- registry.py      # artifact persistence
|   |   |   `-- models/          # SARIMA, Prophet, XGBoost, LSTM
|   |   `-- services/            # forecast service layer
|   |-- scripts/                 # training scripts
|   |-- tests/                   # pytest suite
|   |-- artifacts/               # saved model artifacts
|   `-- data/raw/                # dataset location
|-- frontend/
|   |-- app/                     # Next.js app router
|   |-- components/              # dashboard components
|   `-- lib/                     # API client and types
`-- docs/
    |-- ASSIGNMENT_COVERAGE.md
    |-- RESULTS.md
    `-- VIDEO_SCRIPT.md
```

## Recruiter Snapshot

- Built an end-to-end forecasting product, not just model code.
- Compared classical statistical, additive, tree-based, and neural forecasting approaches.
- Designed leakage-safe validation for time-series data.
- Exposed predictions through a typed REST API and interactive dashboard.
- Added tests and documentation so the project can be reviewed quickly.

## Author

**Nihal Jaiswal**  
Final-year B.Tech IT, REC Banda  
[GitHub](https://github.com/Nihal108-bi) | [HuggingFace](https://huggingface.co/Nihal108-bi) | nihaljaisawal1@gmail.com
