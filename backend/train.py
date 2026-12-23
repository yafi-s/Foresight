"""Train the served model with the evaluated procedure on all data through the protocol's end date.

    python train.py      # needs prices.py and evaluate.py to have run

The served model has no test score of its own: no later data was held out for it. The skill
shown next to its forecasts was measured on the eight walk-forward models built the same way.
"""
import argparse

import causal
import prices
from bundle import SERVING, write_bundle
from forecasters import Data, LSTMEnsemble, interval_quantiles
from protocol import PROTOCOL


def fit_serving_model(panel, protocol):
    data = Data(panel, protocol)
    split = causal.final_split(len(panel.dates), horizons=protocol.horizons, val_days=protocol.val_days,
                               embargo=protocol.embargo, first_usable=data.first_usable)
    model = LSTMEnsemble().fit(data, split)
    val = data.samples(split.val)
    return model, interval_quantiles(data, *val, model.predict(data, *val)), panel.dates[split.val[-1]]


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    model, half_widths, trained_through = fit_serving_model(prices.load_panel(), PROTOCOL)
    write_bundle(SERVING, model, half_widths, trained_through, PROTOCOL)
    print(f"Wrote {SERVING} (origins through {trained_through}, epochs {model.epochs})")


if __name__ == "__main__":
    main()
