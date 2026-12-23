import { useEffect, useState } from 'react';
import {
  Alert, Box, CircularProgress, MenuItem, Paper, Table, TableBody, TableCell, TableContainer, TableHead, TableRow,
  TextField, Typography,
} from '@mui/material';
import { getForecast, getSymbols } from './api';
import type { Forecast, Interval } from './api';
import ForecastChart from './ForecastChart';
import { money, shortDate, signedPercent } from './format';

const verdictText: Record<string, string> = {
  'better than naive': 'In testing, this model beat repeating the last close.',
  'worse than naive': 'In testing, this model did worse than repeating the last close.',
  'not distinguishable from naive': 'In testing, this model could not be told apart from repeating the last close.',
};

const withInterval = (s: Interval) => `${signedPercent(s.value)} (${signedPercent(s.low)} to ${signedPercent(s.high)})`;

export default function StockPrediction() {
  const [symbols, setSymbols] = useState<string[]>([]);
  const [symbol, setSymbol] = useState('');
  const [data, setData] = useState<Forecast | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const request = new AbortController();
    getSymbols(request.signal)
      .then((body) => {
        setSymbols(body.symbols);
        setSymbol(body.symbols[0]);
      })
      .catch((reason: Error) => { if (!request.signal.aborted) setError(reason.message); });
    return () => request.abort();
  }, []);

  useEffect(() => {
    if (!symbol) return;
    // Aborting on change keeps a slow earlier reply from replacing the current symbol.
    const request = new AbortController();
    setData(null);
    setError(null);
    getForecast(symbol, request.signal)
      .then(setData)
      .catch((reason: Error) => { if (!request.signal.aborted) setError(reason.message); });
    return () => request.abort();
  }, [symbol]);

  return (
    <Box component="main" sx={{ maxWidth: 1000, mx: 'auto', px: 2, py: 4 }}>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 2, alignItems: 'center', mb: 3 }}>
        <Typography variant="h4" component="h1" sx={{ flexGrow: 1 }}>Foresight</Typography>
        <TextField select label="Symbol" size="small" value={symbol} sx={{ minWidth: 140 }}
          disabled={!symbols.length} onChange={(event) => setSymbol(event.target.value)}>
          {symbols.map((s) => <MenuItem key={s} value={s}>{s}</MenuItem>)}
        </TextField>
      </Box>

      {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}
      {!data && !error && <Box sx={{ textAlign: 'center', py: 12 }}><CircularProgress aria-label="Loading forecast" /></Box>}

      {data && (
        <>
          <Alert severity={data.skill.verdict === 'better than naive' ? 'success' : 'info'} sx={{ mb: 2 }}>
            {verdictText[data.skill.verdict] ?? data.skill.verdict} One-day skill over all test years and
            symbols: {withInterval(data.skill.pooled[0])}, where zero means the same error.
          </Alert>
          {data.warnings.map((w) => <Alert key={w} severity="warning" sx={{ mb: 2 }}>{w}</Alert>)}

          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" component="h2">
              {data.symbol} closed at {money(data.lastClose)} on {shortDate(data.origin)}
            </Typography>
            <ForecastChart data={data} />
          </Paper>

          <TableContainer component={Paper}>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>Date (estimated)</TableCell>
                  <TableCell align="right">LSTM forecast</TableCell>
                  <TableCell align="right">{Math.round(data.intervalLevel * 100)}% interval</TableCell>
                  <TableCell align="right">Naive</TableCell>
                  <TableCell align="right">Measured skill on {data.symbol} (95% CI)</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {data.forecast.map((point, i) => (
                  <TableRow key={point.horizon}>
                    <TableCell>{shortDate(point.estimatedDate)}</TableCell>
                    <TableCell align="right">{money(point.price)}</TableCell>
                    <TableCell align="right">{money(point.low)} to {money(point.high)}</TableCell>
                    <TableCell align="right">{money(point.naive)}</TableCell>
                    <TableCell align="right">{withInterval(data.skill.symbol[i])}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>

          <Typography variant="body2" color="text.secondary" sx={{ mt: 2 }}>
            Skill is 1 minus the model's error divided by the error of repeating the last close. Dates skip weekends
            but not exchange holidays. Trained on data through {data.model.trainedThrough}. {data.disclaimer}
          </Typography>
        </>
      )}
    </Box>
  );
}
