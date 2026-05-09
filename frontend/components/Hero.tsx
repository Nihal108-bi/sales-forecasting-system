'use client';
import { motion } from 'framer-motion';
import { ArrowDownRight } from 'lucide-react';

const TODAY = new Date().toLocaleDateString('en-GB', {
  day: '2-digit',
  month: 'short',
  year: 'numeric',
}).toUpperCase();

const ISSUE_NO = String(
  Math.floor((Date.now() - new Date('2024-01-01').getTime()) / 86_400_000)
).padStart(4, '0');

export function Hero() {
  return (
    <section className="relative border-b hairline-thick pb-10 pt-6">
      {/* Top masthead line */}
      <div className="mb-8 flex items-center justify-between font-mono text-[11px] uppercase tracking-[0.18em] text-ink-3">
        <span>VOL. I — ISSUE №{ISSUE_NO}</span>
        <span className="hidden md:inline">FORECASTING DESK · INDIA</span>
        <span>{TODAY}</span>
      </div>

      <motion.h1
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
        className="font-display tracking-tightest text-[clamp(3rem,10vw,8rem)] leading-[0.88] text-ink"
      >
        The
        <span className="italic font-light"> State </span>
        <br className="hidden sm:block" />
        of Sales,
        <br className="hidden sm:block" />
        <span className="text-tangerine">Forecast.</span>
      </motion.h1>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.4, duration: 0.8 }}
        className="mt-10 grid gap-8 border-t hairline pt-6 md:grid-cols-12"
      >
        <p className="md:col-span-7 text-lg leading-relaxed text-ink-2 max-w-2xl">
          A production system that trains four model families per state —
          <span className="font-display italic"> ARIMA, Prophet, XGBoost, LSTM </span>—
          and lets the data pick the winner. The next eight weeks, written by mathematics.
        </p>
        <div className="md:col-span-5 md:col-start-9 flex md:justify-end items-end">
          <a
            href="#dashboard"
            className="group inline-flex items-center gap-3 border-b-2 border-ink pb-1 font-mono text-xs uppercase tracking-[0.2em] hover:border-tangerine hover:text-tangerine transition-colors"
          >
            Read the forecast
            <ArrowDownRight
              size={16}
              className="transition-transform group-hover:translate-x-0.5 group-hover:translate-y-0.5"
            />
          </a>
        </div>
      </motion.div>
    </section>
  );
}
