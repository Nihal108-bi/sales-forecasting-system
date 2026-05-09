'use client';
import type { ForecastResponse, ModelMetrics } from '@/lib/types';
import { MODEL_LABEL } from '@/lib/types';

const fmtNum = (n: number) => {
  if (Math.abs(n) >= 1e9) return (n / 1e9).toFixed(2) + 'B';
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(0) + 'K';
  return new Intl.NumberFormat('en-US').format(Math.round(n));
};

interface Props {
  data: ForecastResponse;
}

export function MetricsCard({ data }: Props) {
  const m = data.winner_metrics;
  const totalForecast = data.forecast.reduce((s, p) => s + p.yhat, 0);
  const lastObserved = data.history_tail.at(-1)?.y ?? 0;
  const firstForecast = data.forecast[0]?.yhat ?? 0;
  const wow = ((firstForecast - lastObserved) / lastObserved) * 100;

  return (
    <div className="grid grid-cols-2 gap-px bg-ink/15 md:grid-cols-4">
      <Stat label="Best Model" value={MODEL_LABEL[data.model] ?? data.model} mono={false} />
      <Stat label="MAPE (val)" value={`${m.mape.toFixed(2)}%`} accent={m.mape < 5 ? 'good' : m.mape < 10 ? 'mid' : 'bad'} />
      <Stat
        label="Week 1 Δ"
        value={`${wow >= 0 ? '+' : ''}${wow.toFixed(1)}%`}
        accent={wow >= 0 ? 'good' : 'bad'}
      />
      <Stat label="8-week Total" value={fmtNum(totalForecast)} />
    </div>
  );
}

function Stat({
  label,
  value,
  accent,
  mono = true,
}: {
  label: string;
  value: string;
  accent?: 'good' | 'mid' | 'bad';
  mono?: boolean;
}) {
  const accentColor =
    accent === 'good' ? 'text-moss' : accent === 'bad' ? 'text-rust' : accent === 'mid' ? 'text-tangerine' : 'text-ink';
  return (
    <div className="bg-bone p-5">
      <div className="font-mono text-[10px] uppercase tracking-[0.22em] text-ink-3">{label}</div>
      <div
        className={`mt-3 ${mono ? 'font-mono tabular' : 'font-display tracking-tight'} text-3xl ${accentColor} leading-none`}
      >
        {value}
      </div>
    </div>
  );
}

export function ForecastTable({ data }: Props) {
  return (
    <div className="border border-ink bg-bone">
      <div className="border-b hairline-thick px-6 py-3">
        <span className="font-mono text-[10px] uppercase tracking-[0.25em] text-ink-3">Schedule</span>
        <span className="ml-3 font-display text-lg tracking-tight">Next 8 Weeks</span>
      </div>
      <table className="w-full">
        <thead>
          <tr className="border-b hairline">
            <th className="px-6 py-2 text-left font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3">Week of</th>
            <th className="px-6 py-2 text-right font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3">Forecast</th>
            <th className="px-6 py-2 text-right font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3">Δ vs prev</th>
          </tr>
        </thead>
        <tbody>
          {data.forecast.map((p, i) => {
            const prev = i === 0 ? data.history_tail.at(-1)?.y ?? p.yhat : data.forecast[i - 1].yhat;
            const delta = ((p.yhat - prev) / prev) * 100;
            return (
              <tr key={p.date} className="border-b hairline last:border-b-0 hover:bg-cream-100">
                <td className="px-6 py-3 font-mono text-sm tabular">
                  {new Date(p.date).toLocaleDateString('en-GB', {
                    day: '2-digit',
                    month: 'short',
                    year: 'numeric',
                  })}
                </td>
                <td className="px-6 py-3 text-right font-mono tabular text-base">{fmtNum(p.yhat)}</td>
                <td
                  className={`px-6 py-3 text-right font-mono tabular text-sm ${
                    delta >= 0 ? 'text-moss' : 'text-rust'
                  }`}
                >
                  {delta >= 0 ? '+' : ''}
                  {delta.toFixed(1)}%
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
