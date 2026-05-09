import type {
  ForecastResponse,
  HealthResponse,
  ModelsForStateResponse,
  StateListResponse,
} from './types';

const BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

async function jsonFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    cache: 'no-store',
  });
  if (!r.ok) {
    const text = await r.text().catch(() => '');
    throw new Error(`${r.status} ${r.statusText}: ${text || path}`);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthResponse>('/health'),
  states: () => jsonFetch<StateListResponse>('/states'),
  modelsFor: (state: string) =>
    jsonFetch<ModelsForStateResponse>(`/models/${encodeURIComponent(state)}`),
  forecast: (state: string, horizon_weeks: number) =>
    jsonFetch<ForecastResponse>('/forecast', {
      method: 'POST',
      body: JSON.stringify({ state, horizon_weeks }),
    }),
};

export const API_BASE = BASE;
