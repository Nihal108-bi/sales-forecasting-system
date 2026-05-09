import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'FORECAST/STATE — 8-Week Sales Outlook',
  description:
    'Production-grade time-series forecasting. ARIMA · Prophet · XGBoost · LSTM. Auto-selected per state.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen">{children}</body>
    </html>
  );
}
