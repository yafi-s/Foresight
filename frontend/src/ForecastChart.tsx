import { Area, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { Forecast } from './api';
import { colors, money, shortDate } from './format';

interface Row {
  date: string;
  close?: number;
  forecast?: number;
  naive?: number;
  range?: [number, number];
}

function rows(data: Forecast): Row[] {
  const past: Row[] = data.recent.map((p) => ({ date: p.date, close: p.close }));
  // The forecast lines start at the last close.
  Object.assign(past[past.length - 1], {
    forecast: data.lastClose, naive: data.lastClose, range: [data.lastClose, data.lastClose],
  });
  return [...past, ...data.forecast.map((p) => ({
    date: p.estimatedDate, forecast: p.price, naive: p.naive, range: [p.low, p.high] as [number, number],
  }))];
}

export default function ForecastChart({ data }: { data: Forecast }) {
  const level = Math.round(data.intervalLevel * 100);
  return (
    <ResponsiveContainer width="100%" height={360}>
      <ComposedChart data={rows(data)} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={colors.grid} vertical={false} />
        <XAxis dataKey="date" tickFormatter={shortDate} minTickGap={40} tickLine={false}
          axisLine={{ stroke: colors.grid }} tick={{ fill: colors.muted, fontSize: 12 }} />
        <YAxis domain={['auto', 'auto']} tickFormatter={(v: number) => `$${v}`} width={64} tickLine={false}
          axisLine={false} tick={{ fill: colors.muted, fontSize: 12 }} />
        <Tooltip labelFormatter={shortDate} isAnimationActive={false}
          contentStyle={{ background: colors.surface, border: `1px solid ${colors.grid}`, borderRadius: 4 }}
          itemStyle={{ color: colors.text }}
          formatter={(value: number | number[]) =>
            Array.isArray(value) ? `${money(value[0])} to ${money(value[1])}` : money(value)} />
        <Legend formatter={(name: string) => <span style={{ color: colors.text, fontSize: 13 }}>{name}</span>} />
        <Area dataKey="range" name={`${level}% interval`} fill={colors.model} fillOpacity={0.2} stroke="none"
          legendType="rect" isAnimationActive={false} />
        <Line dataKey="close" name="Close" stroke={colors.text} strokeWidth={2} dot={false} legendType="plainline"
          isAnimationActive={false} />
        <Line dataKey="naive" name="Naive" stroke={colors.naive} strokeWidth={2} strokeDasharray="4 4"
          dot={false} legendType="plainline" isAnimationActive={false} />
        <Line dataKey="forecast" name="LSTM" stroke={colors.model} strokeWidth={2} dot={false}
          legendType="plainline" isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
