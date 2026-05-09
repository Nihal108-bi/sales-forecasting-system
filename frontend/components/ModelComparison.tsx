'use client';
import type { ModelMetrics } from '@/lib/types';
import { MODEL_LABEL } from '@/lib/types';

interface Props {
  metrics: Record<string, ModelMetrics>;
  winner: string;
}

const ALL_MODELS = ['sarima', 'prophet', 'xgboost', 'lstm'] as const;

const fmtN = (n: number) => {
  if (n === Infinity || isNaN(n)) return '—';
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(0) + 'K';
  return n.toFixed(2);
};

export function ModelComparison({ metrics, winner }: Props) {
  // Normalize: include all models; mark unavailable as "not trained"
  const rows = ALL_MODELS.map((name) => ({
    name,
    label: MODEL_LABEL[name],
    metrics: metrics[name],
    available: !!metrics[name],
    winner: name === winner,
  }));

  // For sparkline-style bar widths
  const maxMape = Math.max(
    ...rows.filter((r) => r.available).map((r) => r.metrics!.mape),
    0.001
  );

  return (
    <div className="border border-ink bg-bone">
      <div className="flex items-center justify-between border-b hairline-thick px-6 py-3">
        <div className="flex items-baseline gap-3">
          <span className="font-mono text-[10px] uppercase tracking-[0.25em] text-ink-3">Bench</span>
          <span className="font-display text-xl tracking-tight">Model Comparison</span>
        </div>
        <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3">
          Lower MAPE is better
        </span>
      </div>

      <div className="divide-y hairline">
        {rows.map((r) => (
          <div
            key={r.name}
            className={`px-6 py-4 transition-colors ${r.winner ? 'bg-tangerine/10' : ''}`}
          >
            <div className="flex items-baseline justify-between gap-4">
              <div className="flex items-baseline gap-3">
                <span className="font-display text-2xl tracking-tight">
                  {r.label}
                </span>
                {r.winner && (
                  <span className="font-mono text-[9px] uppercase tracking-[0.25em] text-tangerine">
                    ★ Winner
                  </span>
                )}
                {!r.available && (
                  <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3 italic">
                    not trained
                  </span>
                )}
              </div>
              {r.available && (
                <div className="flex items-baseline gap-6 font-mono tabular text-sm">
                  <span>
                    <span className="text-ink-3 text-[10px] uppercase tracking-[0.2em] mr-2">MAPE</span>
                    <span className={r.winner ? 'text-tangerine font-semibold' : 'text-ink'}>
                      {r.metrics!.mape.toFixed(2)}%
                    </span>
                  </span>
                  <span className="hidden sm:inline">
                    <span className="text-ink-3 text-[10px] uppercase tracking-[0.2em] mr-2">RMSE</span>
                    <span>{fmtN(r.metrics!.rmse)}</span>
                  </span>
                </div>
              )}
            </div>

            {r.available && (
              <div className="mt-3 h-[2px] w-full bg-ink/8">
                <div
                  className={`h-full ${r.winner ? 'bg-tangerine' : 'bg-ink'}`}
                  style={{ width: `${Math.min(100, (r.metrics!.mape / maxMape) * 100)}%` }}
                />
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
