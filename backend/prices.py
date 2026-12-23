"""Download the evaluation prices to a local, git-ignored folder and check them.

    python prices.py            # fetch what is missing, then compare with the manifest

Yahoo's terms do not grant redistribution, so prices are not committed. The manifest
records a SHA-256 per symbol instead. A later split makes Yahoo rescale old prices, which
changes the digest: the evaluation still runs and records the digests it actually used.
"""
import argparse
import csv
import hashlib
import json
import time
from datetime import date
from pathlib import Path

from features import panel_from_rows
from protocol import PROTOCOL
from yahoo import fetch_daily

HERE = Path(__file__).resolve().parent
PRICES = HERE / "var" / "prices"
MANIFEST = HERE / "evaluation" / "prices.manifest.json"
PAUSE_SECONDS = 2.0


def read(symbol, folder=PRICES):
    with (folder / f"{symbol}.csv").open(newline="") as file:
        return [(row[0], *map(float, row[1:])) for row in csv.reader(file)]


def write(symbol, rows, folder=PRICES):
    folder.mkdir(parents=True, exist_ok=True)
    # Four decimals drops float32 noise from the provider.
    lines = [",".join([day, *(f"{v:.4f}" for v in bar), f"{volume:.0f}"]) 
             for day, *bar, volume in rows if volume is not None]
    temporary = folder / f"{symbol}.tmp"
    temporary.write_text("\n".join(lines) + "\n", newline="\n")
    temporary.replace(folder / f"{symbol}.csv")


def describe(symbol, folder=PRICES):
    rows = read(symbol, folder)
    digest = hashlib.sha256((folder / f"{symbol}.csv").read_bytes()).hexdigest()
    return {"rows": len(rows), "first": rows[0][0], "last": rows[-1][0], "sha256": digest}


def load_panel(symbols=PROTOCOL.symbols, folder=PRICES):
    missing = [s for s in symbols if not (folder / f"{s}.csv").exists()]
    if missing:
        raise SystemExit(f"No prices for {', '.join(missing)}. Run: python prices.py")
    return panel_from_rows({s: read(s, folder) for s in symbols})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refetch", action="store_true", help="download again even if a file exists")
    parser.add_argument("--write-manifest", action="store_true", help="record the current files as the reference")
    args = parser.parse_args()
    start, end = date.fromisoformat(PROTOCOL.start), date.fromisoformat(PROTOCOL.end)
    for symbol in PROTOCOL.symbols:
        if args.refetch or not (PRICES / f"{symbol}.csv").exists():
            write(symbol, fetch_daily(symbol, start, end))
            print(f"fetched {symbol}")
            time.sleep(PAUSE_SECONDS)
    found = {symbol: describe(symbol) for symbol in PROTOCOL.symbols}
    if args.write_manifest:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(found, indent=2) + "\n")
    expected = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    changed = [s for s in found if found[s] != expected.get(s)]
    print(f"{len(found) - len(changed)}/{len(found)} symbols match the manifest")
    if changed:
        raise SystemExit(f"Different from the manifest: {', '.join(changed)}")


if __name__ == "__main__":
    main()
