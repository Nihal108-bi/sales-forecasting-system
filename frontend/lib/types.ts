export interface ModelMetrics {
  mape: number;
  rmse: number;
  mae: number;
}

export interface WinnerInfo {
  model: string;
  metrics: ModelMetrics;
}

export interface ForecastPoint {
  date: string;
  yhat: number;
}

export interface HistoryPoint {
  date: string;
  y: number;
}

export interface ForecastResponse {
  state: string;
  horizon_weeks: number;
  model: string;
  winner_metrics: ModelMetrics;
  forecast: ForecastPoint[];
  history_tail: HistoryPoint[];
}

export interface ModelsForStateResponse {
  state: string;
  metrics: Record<string, ModelMetrics>;
  winner: WinnerInfo | null;
}

export interface StateListResponse {
  states: string[];
  count: number;
}

export interface HealthResponse {
  status: 'ok';
  version: string;
  environment: string;
}

export const MODEL_LABEL: Record<string, string> = {
  sarima: 'SARIMA',
  prophet: 'Prophet',
  xgboost: 'XGBoost',
  lstm: 'LSTM',
};
