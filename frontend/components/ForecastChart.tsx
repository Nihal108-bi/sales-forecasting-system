'use client';
import {
  ComposedChart, Line, Area, CartesianGrid, XAxis, YAxis, Tooltip,
  ReferenceLine, ResponsiveContainer,
} from 'recharts';
import { useMemo } from 'react';
import type { ForecastResponse } from '@/lib/types';

const fmtDate = (s: string) =>
  new Date(s).toLocaleDateString('en-GB', { day: '2-digit', month: 'short' });

const fmtNum = (n: number) => {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return n.toFixed(0);
};

export function ForecastChart({ data }: { data: ForecastResponse }) {
  const merged = useMemo(() => {
    const hist = data.history_tail.map((h) => ({
      date: h.date,
      actual: h.y,
      forecast: null as number | null,
    }));
    const fc = data.forecast.map((f) => ({
      date: f.date,
      actual: null as number | null,
      forecast: f.yhat,
    }));
    if (hist.length && fc.length) {
      hist[hist.length - 1] = {
        ...hist[hist.length - 1],
        forecast: hist[hist.length - 1].actual,
      };
    }
    return [...hist, ...fc];
  }, [data]);

  const splitDate = data.history_tail.at(-1)?.date;

  return (
    <div className="border border-ink bg-bone">
      <div className="flex items-center justify-between border-b hairline-thick px-6 py-3 flex-wrap gap-2">
        <div className="flex items-baseline gap-3">
          <span className="font-mono text-[10px] uppercase tracking-[0.25em] text-ink-3">Series</span>
          <span className="font-display text-xl tracking-tight">
            {data.state}
            <span className="font-mono text-xs ml-2 text-ink-3">/ weekly sales</span>
          </span>
        </div>
        <div className="flex items-center gap-4 font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3">
          <span className="inline-flex items-center gap-2">
            <span className="inline-block h-[2px] w-6 bg-ink" />Observed
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="inline-block h-[2px] w-6" style={{ borderTop: '2px dashed #E85D2C' }} />
            Forecast
          </span>
        </div>
      </div>
      <div className="px-2 pt-4 pb-6 sm:px-6">
        <ResponsiveContainer width="100%" height={420}>
          <ComposedChart data={merged} margin={{ top: 20, right: 20, left: 0, bottom: 10 }}>
            <defs>
              <linearGradient id="actualFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#1A1714" stopOpacity={0.12} />
                <stop offset="100%" stopColor="#1A1714" stopOpacity={0} />
              </linearGradient>
              <linearGradient id="forecastFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#E85D2C" stopOpacity={0.18} />
                <stop offset="100%" stopColor="#E85D2C" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#1A1714" strokeOpacity={0.08} vertical={false} />
            <XAxis dataKey="date" tickFormatter={fmtDate} tickLine={false}
              axisLine={{ stroke: '#1A1714', strokeOpacity: 0.3 }} minTickGap={30} />
            <YAxis tickFormatter={fmtNum} tickLine={false} axisLine={false} width={60} />
            <Tooltip
              cursor={{ stroke: '#E85D2C', strokeOpacity: 0.5, strokeDasharray: '3 3' }}
              contentStyle={{
                backgroundColor: '#1A1714', border: 'none', borderRadius: 0,
                color: '#F5F0E8', fontFamily: 'JetBrains Mono, monospace',
                fontSize: 11, padding: '12px 14px',
              }}
              labelFormatter={(v) => new Date(v).toLocaleDateString('en-GB', {
                weekday: 'short', day: '2-digit', month: 'short', year: 'numeric',
              })}
              formatter={(value: any, name: string) => [
                value != null ? new Intl.NumberFormat('en-US').format(value) : '—',
                name === 'actual' ? 'OBSERVED' : 'FORECAST',
              ]}
            />
            {splitDate && (
              <ReferenceLine x={splitDate} stroke="#E85D2C" strokeDasharray="3 4"
                label={{ value: 'NOW', position: 'top', fill: '#E85D2C', fontSize: 10,
                  fontFamily: 'JetBrains Mono, monospace', letterSpacing: '0.2em' }} />
            )}
            <Area type="monotone" dataKey="actual" stroke="none" fill="url(#actualFill)" isAnimationActive={false} />
            <Area type="monotone" dataKey="forecast" stroke="none" fill="url(#forecastFill)" isAnimationActive={false} />
            <Line type="monotone" dataKey="actual" stroke="#1A1714" strokeWidth={1.75} dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="forecast" stroke="#E85D2C" strokeWidth={2} strokeDasharray="6 4"
              dot={{ r: 3, fill: '#E85D2C', stroke: '#F5F0E8', strokeWidth: 1.5 }} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
