# Training Results — Real Dataset

> Trained on the assignment dataset: `Forecasting_Case-_Study.xlsx`
> 8,084 rows · 43 US states · 188 unique dates · range 2019-01-12 → 2023-12-03
> Single category: Beverages

## Dataset characteristics

| Property | Value |
|---|---|
| Total rows | 8,084 |
| Distinct states | 43 |
| Date range | 2019-01-12 to 2023-12-03 |
| Unique dates (raw) | 188 |
| Frequency after preprocessing | Weekly (W) |
| Rows per state after weekly resample | 256 |

The raw dataset has irregular cadence — early observations are sparse (months apart), later observations are weekly with some gaps. The preprocessing pipeline handles this by reindexing to a daily date range, interpolating short gaps (≤7 days, linear), forward/back-filling tails, then resampling to weekly sums.

## Winner selection results

Models compared per state: SARIMA, Prophet, XGBoost (lag features), LSTM. Selection by lowest walk-forward CV MAPE (2-fold rolling origin, 8-week horizon).

### Top 5 states by accuracy

| State | Winner | MAPE | RMSE |
|---|---|---|---|
| Vermont | XGBoost | **1.44%** | $0.32M |
| Connecticut | XGBoost | **1.58%** | $1.72M |
| Massachusetts | XGBoost | **1.62%** | $3.54M |
| Texas | XGBoost | **2.31%** | $22.79M |
| Rhode Island | XGBoost | **2.49%** | $0.76M |

### California — full model bench

| Model | MAPE | RMSE |
|---|---|---|
| SARIMA(1,1,1)(1,1,0,52) | 7.82% | $77.9M |
| Prophet | 7.11% | $68.7M |
| XGBoost | 5.12% | $51.0M |
| **LSTM** ⭐ | **2.85%** | **$26.2M** |

LSTM wins California — the largest state by sales volume — by a clear margin.

### Texas — full model bench

| Model | MAPE | RMSE |
|---|---|---|
| SARIMA(1,0,1)(1,1,1,52) | 6.77% | $70.5M |
| Prophet | 5.31% | $54.5M |
| **XGBoost** ⭐ | **2.31%** | **$22.8M** |

### Aggregate

| Metric | Value |
|---|---|
| Average MAPE across all 43 states | **3.62%** |
| Best per-state MAPE | 1.44% (Vermont) |
| Worst per-state MAPE | 5.93% (Nebraska) |
| Winner distribution | XGBoost: 42 · LSTM: 1 |

## Why XGBoost dominates here

- The dataset has only ~256 weekly observations per state — at the low end for SARIMA seasonal terms (s=52) and at the low end for LSTM training data.
- The engineered lag features (t-1, t-2, t-4, t-8) plus rolling means capture the weekly autocorrelation structure efficiently for tree models.
- XGBoost is fast, handles missing values natively, and the gradient-boosted trees pick up nonlinear interactions between calendar features and lags that ARIMA cannot model.

LSTM still wins California because that series has the most data points and the strongest nonlinear seasonal pattern; with longer history per state the LSTM advantage would likely extend to more states.

## Sample 8-week forecast — California (LSTM)

Generated via the live API:

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"state":"California","horizon_weeks":8}'
```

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

## Reproducing these results

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Drop Forecasting_Case-_Study.xlsx into data/raw/ then:
python scripts/train_all.py
uvicorn app.main:app --port 8000
```
