'use client';
import { useEffect, useRef, useState } from 'react';
import { ChevronDown } from 'lucide-react';
import clsx from 'clsx';

interface Props {
  states: string[];
  value: string | null;
  onChange: (s: string) => void;
}

export function StateSelector({ states, value, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', close);
    return () => document.removeEventListener('mousedown', close);
  }, []);

  return (
    <div ref={ref} className="relative">
      <label className="block font-mono text-[10px] uppercase tracking-[0.2em] text-ink-3 mb-2">
        Region
      </label>
      <button
        onClick={() => setOpen((o) => !o)}
        className="group flex w-full items-center justify-between border border-ink bg-bone px-4 py-3 text-left font-display text-2xl tracking-tight hover:bg-cream-100 transition-colors"
      >
        <span className={clsx(value ? 'text-ink' : 'text-ink-3 italic')}>
          {value ?? 'Select a state…'}
        </span>
        <ChevronDown
          size={20}
          className={clsx(
            'transition-transform duration-200',
            open && 'rotate-180'
          )}
        />
      </button>

      {open && (
        <div className="absolute z-20 mt-1 max-h-[60vh] w-full overflow-auto border border-ink bg-bone shadow-2xl">
          {states.length === 0 && (
            <div className="px-4 py-3 font-mono text-xs text-ink-3">
              No trained states. Run <code>python scripts/train_all.py</code>.
            </div>
          )}
          {states.map((s, i) => (
            <button
              key={s}
              onClick={() => {
                onChange(s);
                setOpen(false);
              }}
              className={clsx(
                'flex w-full items-baseline justify-between border-b hairline px-4 py-3 text-left transition-colors hover:bg-tangerine hover:text-cream',
                value === s && 'bg-ink text-cream'
              )}
            >
              <span className="font-display text-xl tracking-tight">{s}</span>
              <span className="font-mono text-[10px] uppercase tracking-[0.2em] opacity-60">
                №{String(i + 1).padStart(2, '0')}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
