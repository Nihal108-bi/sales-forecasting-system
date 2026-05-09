'use client';
import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Activity, AlertCircle, RefreshCw } from 'lucide-react';

import { Hero } from '@/components/Hero';
import { StateSelector } from '@/components/StateSelector';
import { ForecastChart } from '@/components/ForecastChart';
import { MetricsCard, ForecastTable } from '@/components/MetricsCard';
import { ModelComparison } from '@/components/ModelComparison';
import { api } from '@/lib/api';
import type { ForecastResponse, ModelsForStateResponse } from '@/lib/types';

export default function Page() {
  const [states, setStates] = useState<string[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [horizon, setHorizon] = useState(8);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [modelsInfo, setModelsInfo] = useState<ModelsForStateResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  // Boot: load list of states
  useEffect(() => {
    (async () => {
      try {
        const r = await api.states();
        setStates(r.states);
        if (r.states.length > 0) setSelected(r.states[0]);
      } catch (e: any) {
        setBootError(e.message ?? 'Failed to reach the API');
      }
    })();
  }, []);

  // When state changes, fetch forecast + models
  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    (async () => {
      setLoading(true);
      setError(null);
      try {
        const [fc, mi] = await Promise.all([
          api.forecast(selected, horizon),
          api.modelsFor(selected),
        ]);
        if (cancelled) return;
        setForecast(fc);
        setModelsInfo(mi);
      } catch (e: any) {
        if (!cancelled) setError(e.message ?? 'Forecast failed');
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selected, horizon]);

  return (
    <main className="relative mx-auto max-w-[1400px] px-5 pb-20 pt-6 sm:px-8 lg:px-12">
      <Hero />

      {bootError && (
        <ErrorBlock
          title="Backend Unreachable"
          message={bootError}
          hint={
            <>
              Set <code className="font-mono text-tangerine">NEXT_PUBLIC_API_URL</code> to your
              FastAPI backend, or run <code className="font-mono text-tangerine">uvicorn app.main:app</code>{' '}
              locally.
            </>
          }
        />
      )}

      {!bootError && (
        <section id="dashboard" className="mt-12">
          {/* Control bar */}
          <div className="mb-8 grid gap-6 md:grid-cols-12">
            <div className="md:col-span-5">
              <StateSelector states={states} value={selected} onChange={setSelected} />
            </div>
            <div className="md:col-span-3">
              <label className="block font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3 mb-2">
                Horizon (weeks)
              </label>
              <div className="flex border border-ink">
                {[4, 8, 12, 26].map((h) => (
                  <button
                    key={h}
                    onClick={() => setHorizon(h)}
                    className={`flex-1 border-l hairline-thick first:border-l-0 px-3 py-3 font-mono tabular text-sm transition-colors ${
                      horizon === h ? 'bg-ink text-cream' : 'bg-bone hover:bg-cream-100'
                    }`}
                  >
                    {h}
                  </button>
                ))}
              </div>
            </div>
            <div className="md:col-span-4 flex items-end justify-end">
              <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3 flex items-center gap-2">
                <Activity size={12} className="text-moss" />
                {loading ? 'Computing forecast...' : forecast ? `Model: ${forecast.model.toUpperCase()}` : 'Idle'}
              </div>
            </div>
          </div>

          {error && <ErrorBlock title="Forecast Error" message={error} />}

          {forecast && !error && (
            <motion.div
              key={selected + '-' + horizon}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
              className="space-y-8"
            >
              {/* Top metrics row */}
              <MetricsCard data={forecast} />

              {/* Main chart */}
              <ForecastChart data={forecast} />

              {/* Side-by-side: model comparison + forecast table */}
              <div className="grid gap-8 lg:grid-cols-5">
                <div className="lg:col-span-3">
                  {modelsInfo && (
                    <ModelComparison
                      metrics={modelsInfo.metrics}
                      winner={modelsInfo.winner?.model ?? forecast.model}
                    />
                  )}
                </div>
                <div className="lg:col-span-2">
                  <ForecastTable data={forecast} />
                </div>
              </div>

              {/* Pull quote / explainer */}
              <Methodology />
            </motion.div>
          )}

          {loading && !forecast && (
            <div className="flex items-center gap-3 border border-ink bg-bone p-12 text-ink-3">
              <RefreshCw size={16} className="animate-spin" />
              <span className="font-mono text-xs uppercase tracking-[0.2em]">Computing forecast...</span>
            </div>
          )}
        </section>
      )}

      <Footer />
    </main>
  );
}

function ErrorBlock({
  title,
  message,
  hint,
}: {
  title: string;
  message: string;
  hint?: React.ReactNode;
}) {
  return (
    <div className="my-10 border-l-4 border-tangerine bg-bone p-6">
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 text-tangerine" size={18} />
        <div>
          <div className="font-display text-xl tracking-tight">{title}</div>
          <div className="mt-1 font-mono text-xs text-ink-3">{message}</div>
          {hint && <div className="mt-3 text-sm text-ink-2">{hint}</div>}
        </div>
      </div>
    </div>
  );
}

function Methodology() {
  return (
    <article className="border-t hairline-thick pt-10">
      <div className="grid gap-8 md:grid-cols-12">
        <div className="md:col-span-3">
          <span className="font-mono text-[10px] uppercase tracking-[0.25em] text-ink-3">
            Methodology
          </span>
          <h3 className="mt-2 font-display text-3xl leading-tight tracking-tightest">
            How the
            <br />
            <span className="italic">forecast</span> is made.
          </h3>
        </div>
        <div className="md:col-span-9 grid gap-6 sm:grid-cols-2 text-ink-2 leading-relaxed">
          <p>
            For every state we fit four model families in parallel —{' '}
            <span className="font-display italic">SARIMA</span>, <span className="font-display italic">Prophet</span>,{' '}
            <span className="font-display italic">XGBoost</span> with engineered lag features, and an{' '}
            <span className="font-display italic">LSTM</span> sequence model. They differ in how they
            see the world.
          </p>
          <p>
            Validation uses <span className="font-mono text-sm">rolling-origin</span> cross-validation:
            three walk-forward folds with an 8-week holdout each, no leakage. The model with the
            lowest mean absolute percentage error wins, ties broken by RMSE.
          </p>
          <p>
            Feature engineering includes lag values at <span className="font-mono text-sm">t-1</span>,{' '}
            <span className="font-mono text-sm">t-2</span>, <span className="font-mono text-sm">t-4</span>,{' '}
            <span className="font-mono text-sm">t-8</span>; rolling mean and std at 4 and 12 weeks;
            calendar features (month, quarter, week-of-year, weekend, month-start/end); and a holiday
            flag from the US national calendar.
          </p>
          <p>
            Missing weeks are linearly interpolated. Per-state scalers are fit on training folds only.
            Multi-step forecasts use recursive prediction for tree and sequence models, and direct
            prediction for SARIMA and Prophet.
          </p>
        </div>
      </div>
    </article>
  );
}

function Footer() {
  return (
    <footer className="mt-16 border-t hairline-thick pt-8 font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3">
      <div className="flex flex-wrap justify-between gap-4">
        <span>Forecast/State · Time Series Forecasting Engine</span>
        <span>
          Built by Nihal Jaiswal · <a className="hover:text-tangerine" href="https://github.com/Nihal108-bi">GitHub</a>
        </span>
      </div>
    </footer>
  );
}
