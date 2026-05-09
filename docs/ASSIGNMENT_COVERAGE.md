# Assignment Requirements — Coverage Map

Every requirement in the brief, mapped to the file that satisfies it.

## Mandatory deliverables

| Requirement | File · Function | Notes |
|---|---|---|
| Train multiple algorithms | `app/ml/trainer.py:train_one_state` | Trains all 4 models per state |
| Compare and select best model | `app/ml/selector.py:pick_best` | MAPE-primary, RMSE/MAE tiebreak |
| Expose via REST API | `app/main.py` + `app/api/routes.py` | FastAPI, OpenAPI at `/docs` |
| Real backend service design | `app/{api,core,ml,services}/` | Layered, typed, tested, logged |

## Mandatory models

| Model | File | Lines |
|---|---|---|
| ARIMA / SARIMA | `app/ml/models/arima_model.py` | statsmodels SARIMAX, AIC grid search, fallback to non-seasonal when n<104 |
| Facebook Prophet | `app/ml/models/prophet_model.py` | Yearly + weekly seasonality, US holiday calendar |
| XGBoost (lag features) | `app/ml/models/xgboost_model.py` | Recursive multi-step forecasting |
| LSTM (deep learning) | `app/ml/models/lstm_model.py` | seq-to-one, MinMax scaled, EarlyStopping |

## Feature engineering (critical part)

| Required | Implementation | File |
|---|---|---|
| Lag features (t-1, t-7, t-30) | `lag_1, lag_2, lag_4, lag_8` for weekly data; `lag_1, lag_7, lag_14, lag_30` for daily | `app/ml/features.py` |
| Rolling mean / std | 4-week and 12-week (weekly); 7d/30d (daily) | `app/ml/features.py:_lag_and_rolling` |
| Day of week, month | `dayofweek, month, quarter, weekofyear, is_weekend, is_month_start, is_month_end` | `app/ml/features.py:_calendar_features` |
| Holiday flag | `is_holiday` via `holidays` package, US calendar | `app/ml/features.py:_calendar_features` |
| Train/val split — no leakage | `time_split` (final hold-out) and `rolling_origin_splits` (CV) | `app/ml/features.py` |

**Leakage prevention is enforced and tested.** All 5 unit tests in `tests/test_features.py` verify that `lag_n` at row `i` equals `sales` at row `i-n`, never row `i`, and that rolling windows use only past values via `.shift(1)`.

## Required problem-statement points

| Requirement | How it's satisfied |
|---|---|
| 8-week forecast per state | Default `horizon_weeks=8` in `Settings`; configurable via API request body |
| Handle missing dates / missing values | `app/ml/preprocessing.py` — daily date-range reindex → linear interpolation (≤7 day gaps) → ffill/bfill tails → weekly resample |
| Handle seasonality & trend | Prophet (yearly + weekly), SARIMA (s=52), XGBoost (calendar+lag features), LSTM (12-week sequence) |
| Auto-select best model | `selector.py:pick_best` runs after CV; persists `winner.json` per state |
| Serve via API | 5 endpoints: `/health`, `/states`, `/models/{state}`, `/forecast`, `/retrain` |

## Production-readiness extras

| Aspect | File |
|---|---|
| Configuration | `app/core/config.py` — pydantic-settings, env-overridable |
| Structured logging | `app/core/logger.py` — loguru |
| Dependency pinning | `backend/requirements.txt` — exact versions |
| Type safety | Pydantic schemas everywhere (`app/api/schemas.py`) |
| CORS | Configured in `app/main.py` for the local Next.js dev server |
| Tests | `tests/test_features.py` (5) + `tests/test_api.py` (4) |
| Documentation | `README.md`, `docs/RESULTS.md`, `docs/VIDEO_SCRIPT.md` |

## Frontend

| Item | Notes |
|---|---|
| Impressive UI | Editorial financial-terminal aesthetic — Fraunces serif + JetBrains Mono, cream/ink/tangerine palette, paper-grain texture (`frontend/`) |
| Stack | Next.js 14, TypeScript, Tailwind, Recharts, Framer Motion |
| Video walkthrough script | `docs/VIDEO_SCRIPT.md` — 4-minute structured script |

## Verification on the actual dataset

Real numbers from running the system on the supplied xlsx — see `docs/RESULTS.md`:

- 43 states processed, 256 weekly observations each after preprocessing
- All 4 models successfully trained on California
- Average MAPE across all states: **3.62%**
- Best single-state MAPE: 1.44% (Vermont)
- API responds correctly to all 4 endpoint paths
- 9/9 unit tests pass
