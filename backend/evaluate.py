"""Walk-forward evaluation of the LSTM against naive, drift, AR and ridge.

    python evaluate.py                      # market data (run prices.py first)
    python evaluate.py --synthetic ar       # positive control: a weak planted signal
    python evaluate.py --synthetic null     # negative control: a pure random walk
    python evaluate.py --report DIR         # recompute the tables from DIR's daily sums
"""
import argparse
import csv
import json
import os
import platform
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import causal
import numpy as np
import scoring
from forecasters import BASELINES, Data, LSTMEnsemble, interval_quantiles
from protocol import PROTOCOL

HERE = Path(__file__).resolve().parent
EVALUATION = HERE / "evaluation"
MODELS = ("naive", "drift", "ar", "ridge", "lstm")


def folds(data):
    p = data.protocol
    return causal.walk_forward(data.panel.dates, p.test_years, horizons=p.horizons, val_days=p.val_days,
                               embargo=p.embargo, first_usable=data.first_usable)


def run_fold(data, split, forecasters=(*BASELINES, LSTMEnsemble)):
    """Fit on the split and forecast its test origins: {name: (forecast, half_width)}."""
    test = data.samples(split.test)
    val = data.samples(split.val)
    forecasts, widths, fitted = {}, {}, {}
    for forecaster in forecasters:
        model = forecaster().fit(data, split)
        fitted[model.name] = model
        forecasts[model.name] = model.predict(data, *test)
        widths[model.name] = interval_quantiles(data, *val, model.predict(data, *val))
    return forecasts, widths, fitted


def evaluate(panel, protocol=PROTOCOL, log=print):
    data = Data(panel, protocol)
    daily, by_symbol, fold_log, errors = [], [], [], []
    for split in folds(data):
        began = time.perf_counter()
        forecasts, widths, fitted = run_fold(data, split)
        lstm = fitted["lstm"]
        rows, columns = data.samples(split.test)
        for seed, member in zip(protocol.lstm_seeds, lstm.predict_members(data, rows, columns)):
            forecasts[f"lstm_seed{seed}"], widths[f"lstm_seed{seed}"] = member, widths["lstm"]
        _, _, table = scoring.daily_table(data, split, forecasts, widths)
        day = data.panel.dates
        for name, metrics in table.items():
            for keys, sink in ((rows, daily), (columns, by_symbol)):
                if keys is columns and name not in MODELS:
                    continue
                for key in np.unique(keys):
                    mine = keys == key
                    sums = {m: metrics[m][mine].sum(axis=0) for m in scoring.METRICS}
                    label = str(day[key]) if keys is rows else (split.name, panel.symbols[key])
                    for h in range(protocol.horizons):
                        sink.append((label, name, h + 1, *(float(sums[m][h]) for m in scoring.METRICS)))
        # Per-symbol intervals need per-date errors. Those stay in memory: published, they
        # would reveal each symbol's returns.
        errors.append({name: (columns, table[name]["scaled_error"]) for name in ("naive", "lstm")})
        fold_log.append({
            "test_year": split.name,
            "train": [str(day[split.train[0]]), str(day[split.train[-1]])],
            "validation": [str(day[split.val[0]]), str(day[split.val[-1]])],
            "test": [str(day[rows.min()]), str(day[rows.max()])],
            "train_samples": int(data.labelled[split.train].sum()),
            "test_forecasts": len(rows),
            "ridge_alpha": fitted["ridge"].alpha,
            "lstm_epochs": lstm.epochs,
            "seconds": round(time.perf_counter() - began, 1),
        })
        log(f"{split.name}: {len(rows)} forecasts, epochs {lstm.epochs}, {fold_log[-1]['seconds']}s")
    return daily, by_symbol, fold_log, symbol_skill(panel, protocol, errors)


def symbol_skill(panel, protocol, errors):
    """LSTM skill per symbol and horizon, the figure served next to each forecast."""
    out = {}
    for column, symbol in enumerate(panel.symbols):
        naive, model = (np.concatenate([e[name][1][e[name][0] == column] for e in errors])
                        for name in ("naive", "lstm"))
        index = scoring.block_indices(len(naive), protocol.bootstrap_block, protocol.bootstrap_resamples,
                                      protocol.bootstrap_seed)
        out[symbol] = [{"horizon": h + 1, "n": len(naive),
                        **scoring.ratio_interval(naive[:, h] - model[:, h], naive[:, h], index)}
                       for h in range(protocol.horizons)]
    return out


def pooled_metrics(daily, protocol=PROTOCOL):
    """All pooled metrics from the per-date sums alone."""
    table = {}
    for label, name, h, *values in daily:
        table.setdefault((name, int(h)), []).append((label, *map(float, values)))
    out = {}
    index = None
    for (name, h), rows in sorted(table.items()):
        rows.sort()
        columns = dict(zip(scoring.METRICS, np.array([r[1:] for r in rows]).T))
        reference = sorted(table[("naive", h)])
        naive = dict(zip(scoring.METRICS, np.array([r[1:] for r in reference]).T))
        if index is None:
            index = scoring.block_indices(len(rows), protocol.bootstrap_block, protocol.bootstrap_resamples,
                                          protocol.bootstrap_seed)
        out.setdefault(name, {})[str(h)] = scoring.summarise(columns, naive, index)
    return out


def relative_skill(daily, model, reference, h, protocol=PROTOCOL):
    """Skill of one model against another, from the same daily sums."""
    column = 3 + scoring.METRICS.index("scaled_error")
    chosen = sorted(row for row in daily if int(row[2]) == h)
    errors = {name: np.array([float(row[column]) for row in chosen if row[1] == name]) for name in (model, reference)}
    index = scoring.block_indices(len(errors[model]), protocol.bootstrap_block, protocol.bootstrap_resamples,
                                  protocol.bootstrap_seed)
    return scoring.ratio_interval(errors[reference] - errors[model], errors[reference], index)


def write_csv(path, header, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in row] for row in rows])


def read_daily(folder):
    with (folder / "daily_sums.csv").open(newline="") as file:
        return [tuple(row) for row in list(csv.reader(file))[1:]]


def percent(x, digits=2):
    return f"{100 * x:+.{digits}f}%"


def report(folder, protocol=PROTOCOL):
    """Markdown tables, recomputed from the committed daily sums."""
    daily = read_daily(folder)
    metrics = pooled_metrics(daily, protocol)
    lines = []
    for h in range(1, protocol.horizons + 1):
        first = metrics["naive"][str(h)]
        lines += [f"\nHorizon {h} day{'s' if h > 1 else ''} "
                  f"({first['n_forecasts']:,} forecasts on {first['n_dates']:,} dates)\n",
                  "| Model | MASE | Skill vs naive (95% CI) | Direction (95% CI) | Direction minus always-up (95% CI)"
                  " | 90% interval coverage | Price MAPE |",
                  "|---|---|---|---|---|---|---|"]
        for name in MODELS:
            m = metrics[name][str(h)]
            s = m["skill"]
            skill = "0 (reference)" if name == "naive" else (
                f"{percent(s['value'])} ({percent(s['low'])} to {percent(s['high'])})")
            direction = gap = "n/a"
            if "direction" in m:
                d, g = m["direction"], m["direction_minus_always_up"]
                direction = f"{100 * d['value']:.1f}% ({100 * d['low']:.1f} to {100 * d['high']:.1f})"
                gap = f"{100 * g['value']:+.1f} pp ({100 * g['low']:+.1f} to {100 * g['high']:+.1f})"
            lines.append(f"| {name} | {m['mase']:.4f} | {skill} | {direction} | {gap} | "
                         f"{100 * m['coverage']['value']:.1f}% | {m['price_mape']:.3f}% |")
    # Added after the first market run, to separate skill from the upward drift of these stocks.
    lines += ["\nPost hoc: LSTM error relative to drift, and the spread between single seeds\n",
              "| Horizon | Skill vs drift (95% CI) | Skill vs naive by seed |", "|---|---|---|"]
    for h in range(1, protocol.horizons + 1):
        s = relative_skill(daily, "lstm", "drift", h, protocol)
        seeds = ", ".join(percent(metrics[f"lstm_seed{seed}"][str(h)]["skill"]["value"])
                          for seed in protocol.lstm_seeds)
        lines.append(f"| {h} | {percent(s['value'])} ({percent(s['low'])} to {percent(s['high'])}) | {seeds} |")
    return "\n".join(lines).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", choices=("null", "ar"))
    parser.add_argument("--out", type=Path, help="output folder (default: evaluation/<run name>)")
    parser.add_argument("--report", type=Path, metavar="DIR")
    args = parser.parse_args()
    if args.report:
        print(report(args.report))
        return
    if args.synthetic:
        import synthetic
        panel, name = synthetic.panel(args.synthetic), f"synthetic-{args.synthetic}"
        source = name
    else:
        import prices
        panel, name = prices.load_panel(), "market"
        source = {s: prices.describe(s) for s in PROTOCOL.symbols}
    folder = args.out or EVALUATION / name
    if (folder / "results.json").exists():
        raise SystemExit(f"{folder} already holds a result. Choose another --out; evidence is not overwritten.")
    began = time.perf_counter()
    daily, by_symbol, fold_log, symbols = evaluate(panel)
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "daily_sums.csv", ("date", "model", "horizon", *scoring.METRICS), daily)
    write_csv(folder / "symbol_sums.csv", ("test_year", "symbol", "model", "horizon", *scoring.METRICS),
              [(*label, *rest) for label, *rest in by_symbol])
    pooled = pooled_metrics(read_daily(folder))
    primary = pooled["lstm"][str(PROTOCOL.primary_horizon)]["skill"]
    result = {
        "protocol": asdict(PROTOCOL), "protocol_sha256": PROTOCOL.digest(), "source": source,
        "verdict": scoring.verdict(primary), "folds": fold_log, "pooled": pooled, "lstm_skill_by_symbol": symbols,
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(), "cpus": os.cpu_count(),
            **{p: version(p) for p in ("numpy", "keras")},
            "tensorflow": __import__("tensorflow").__version__,
            "seconds": round(time.perf_counter() - began, 1)},
    }
    (folder / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(report(folder))
    print(f"\nLSTM at the primary horizon: {result['verdict']}")


if __name__ == "__main__":
    main()
