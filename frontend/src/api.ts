export interface Interval { value: number; low: number; high: number }
export interface HorizonSkill extends Interval { horizon: number }

export interface ForecastPoint {
  horizon: number;
  estimatedDate: string;
  price: number;
  low: number;
  high: number;
  naive: number;
}

export interface Forecast {
  symbol: string;
  origin: string;
  lastClose: number;
  forecast: ForecastPoint[];
  intervalLevel: number;
  skill: {
    verdict: string;
    pooled: HorizonSkill[];
    symbol: HorizonSkill[];
    pooledCoverage: Interval;
  };
  model: { trainedThrough: string; ageDays: number };
  recent: { date: string; close: number }[];
  warnings: string[];
  disclaimer: string;
}

async function get<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    throw new Error(typeof detail === 'string' ? detail : `The server answered with status ${response.status}.`);
  }
  return body as T;
}

export const getSymbols = (signal: AbortSignal) => get<{ symbols: string[] }>('/api/symbols', signal);
export const getForecast = (symbol: string, signal: AbortSignal) =>
  get<Forecast>(`/api/predict/${encodeURIComponent(symbol)}`, signal);
