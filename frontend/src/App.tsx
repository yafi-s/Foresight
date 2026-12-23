import { CssBaseline, ThemeProvider, createTheme } from '@mui/material';
import StockPrediction from './StockPrediction';
import { colors } from './format';

const theme = createTheme({
  palette: {
    mode: 'dark',
    background: { default: '#0c0a1d', paper: colors.surface },
    primary: { main: colors.model },
    text: { primary: colors.text, secondary: colors.muted },
  },
});

export default function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <StockPrediction />
    </ThemeProvider>
  );
}
