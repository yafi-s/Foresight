export const colors = {
  surface: '#14122b',
  text: '#efefef',
  muted: '#a9a7bd',
  grid: '#35324f',
  model: '#3987e5',
  naive: '#d95926',
};

export const money = (value: number) => `$${value.toFixed(2)}`;

/** "2026-12-22" to "Dec 22". Parsed by hand: new Date() reads it as UTC, one day early in the Americas. */
export function shortDate(iso: string): string {
  const [year, month, day] = iso.split('-').map(Number);
  return new Date(year, month - 1, day).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

export const signedPercent = (value: number) => `${value >= 0 ? '+' : '−'}${Math.abs(value * 100).toFixed(2)}%`;
