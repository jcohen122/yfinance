#!/usr/bin/env python
"""
Bulk downloader for yfinance fundamentals (balance sheet, income statement,
cash flow) across thousands of tickers.

Produces one row per (symbol, period) with every reported field as a column,
named in snake_case:

    Symbol,Metric,period_ending,cash_and_cash_equivalents,total_assets,...
    AAPL,0,2024-09-28,29943000000.0,364980000000.0,...
    AAPL,1,2023-09-30,29965000000.0,352583000000.0,...

``Metric`` is the period index: 0 is the most recent period, 1 the one before,
and so on.

Usage
-----
    # a handful of tickers
    python examples/bulk_fundamentals.py AAPL MSFT --out out.xlsx

    # thousands, from a text file (one symbol per line)
    python examples/bulk_fundamentals.py --tickers-file sp1500.txt --out bs.xlsx

    # reuse the symbol list (and column order) of a previous workbook
    python examples/bulk_fundamentals.py --from-excel old.xlsx --out new.xlsx

    # quarterly cash flow instead of the annual balance sheet
    python examples/bulk_fundamentals.py --tickers-file t.txt \
        --statement cashflow --freq quarterly --out cf.xlsx

Progress is streamed to ``<out>.jsonl`` as each ticker completes, so a run
that dies half way through (rate limit, network, Ctrl-C) can be restarted with
``--resume`` and will only fetch what is missing.

Rate limits
-----------
Yahoo throttles aggressively on bulk scraping: every request is retried with
exponential backoff, and ``--sleep`` puts a pause between tickers. For a few
thousand symbols expect a long run — that is the API, not the script. Keep
``--workers`` low (1-4); more threads mostly buys you HTTP 429s.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf
except ImportError:  # running from a checkout without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import yfinance as yf

STATEMENTS = {
    "balance": "get_balance_sheet",
    "income": "get_income_stmt",
    "cashflow": "get_cash_flow",
}
ID_COLUMNS = ["Symbol", "Metric", "period_ending"]

# Field names changed in yfinance at some point: older exports carry the names
# on the right. --legacy-names renames the current fields back, so a new run
# lands in the same columns as an older workbook.
LEGACY_ALIASES = {
    "current_assets": "total_current_assets",
    "gross_ppe": "plant_property_equipment_gross",
    "net_ppe": "plant_property_equipment_net",
    "inventory": "inventories",
    "receivables": "net_receivables",
    "stockholders_equity": "total_common_equity",
    "total_equity_gross_minority_interest": "total_equity_non_controlling_interests",
    "other_short_term_investments": "short_term_investments",
}

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def to_snake(label: str) -> str:
    """'PlantPropertyEquipmentNet' -> 'plant_property_equipment_net'.

    Matches the naming yfinance's raw (``pretty=False``) field labels produce,
    including the quirky ones such as ``DuefromRelatedPartiesCurrent`` ->
    ``duefrom_related_parties_current``.
    """
    label = str(label).strip().replace(" ", "")
    return _CAMEL_BOUNDARY.sub("_", label).lower()


def read_tickers(args) -> list[str]:
    tickers: list[str] = list(args.tickers)

    if args.tickers_file:
        text = Path(args.tickers_file).read_text()
        tickers += [line.split(",")[0].strip()
                    for line in text.splitlines() if line.strip()]

    if args.from_excel:
        df = _read_table(args.from_excel, usecols=[args.symbol_column])
        tickers += df[args.symbol_column].dropna().astype(str).tolist()

    seen, unique = set(), []
    for t in tickers:
        t = t.strip().upper()
        if t and t not in seen:
            seen.add(t)
            unique.append(t)
    if not unique:
        raise SystemExit("no tickers given: pass them as arguments, or use "
                         "--tickers-file / --from-excel")
    return unique


def _read_table(path, **kwargs) -> pd.DataFrame:
    path = str(path)
    if path.lower().endswith((".csv", ".txt")):
        return pd.read_csv(path, **kwargs)
    return pd.read_excel(path, **kwargs)


def fetch_one(symbol: str, statement: str = "balance", freq: str = "yearly",
              retries: int = 4, backoff: float = 2.0,
              legacy_names: bool = False) -> list[dict]:
    """Fetch one ticker's statement and return it as a list of row dicts.

    Raises the last exception if every attempt fails.
    """
    getter = STATEMENTS[statement]
    last_error = None

    for attempt in range(retries + 1):
        try:
            df = getattr(yf.Ticker(symbol), getter)(freq=freq, pretty=False)
            break
        except Exception as exc:  # network, rate limit, malformed payload
            last_error = exc
            if attempt == retries:
                raise
            time.sleep(backoff * (2 ** attempt))
    else:  # pragma: no cover - defensive
        raise last_error

    if df is None or len(df) == 0:
        return []

    rows = []
    # columns are period timestamps, most recent first
    for period_index, period in enumerate(df.columns):
        series = df[period].dropna()
        if series.empty:
            continue
        row = {
            "Symbol": symbol,
            "Metric": period_index,
            "period_ending": pd.Timestamp(period).date().isoformat(),
        }
        for label, value in series.items():
            name = to_snake(label)
            if legacy_names:
                name = LEGACY_ALIASES.get(name, name)
            row[name] = value
        rows.append(row)
    return rows


def load_partial(path: Path) -> tuple[list[dict], set[str]]:
    """Read the .jsonl progress file written by a previous run."""
    rows, done = [], set()
    if not path.exists():
        return rows, done
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:  # truncated last line after a crash
                continue
            done.add(record["symbol"])
            rows.extend(record["rows"])
    return rows, done


def order_columns(df: pd.DataFrame, template: str | None) -> pd.DataFrame:
    """Put the id columns first; optionally follow a template file's order."""
    if template:
        wanted = list(_read_table(template, nrows=0).columns)
        extra = [c for c in df.columns if c not in wanted]
        if extra:
            print(f"note: {len(extra)} column(s) not in the template were "
                  f"appended at the end: {extra[:8]}"
                  f"{'...' if len(extra) > 8 else ''}")
        ordered = [c for c in wanted if c in df.columns] + extra
        return df[ordered]

    rest = sorted(c for c in df.columns if c not in ID_COLUMNS)
    return df[[c for c in ID_COLUMNS if c in df.columns] + rest]


def write_output(df: pd.DataFrame, out: Path, sheet_name: str) -> None:
    if out.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            raise SystemExit("writing .xlsx needs openpyxl: pip install openpyxl")
        df.to_excel(out, sheet_name=sheet_name, index=False)
    else:
        df.to_csv(out, index=False)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tickers", nargs="*", help="ticker symbols")
    p.add_argument("--tickers-file", metavar="PATH",
                   help="text/CSV file with one symbol per line (first column)")
    p.add_argument("--from-excel", metavar="PATH",
                   help="take the symbol list from an existing CSV/XLSX")
    p.add_argument("--symbol-column", default="Symbol",
                   help="symbol column name for --from-excel (default: Symbol)")
    p.add_argument("--statement", default="balance",
                   choices=sorted(STATEMENTS), help="default: balance")
    p.add_argument("--freq", default="yearly", choices=["yearly", "quarterly"],
                   help="default: yearly")
    p.add_argument("--out", default="fundamentals.xlsx",
                   help="output .xlsx or .csv (default: fundamentals.xlsx)")
    p.add_argument("--columns-like", metavar="PATH",
                   help="reuse the column order of an existing CSV/XLSX")
    p.add_argument("--legacy-names", action="store_true",
                   help="rename renamed fields to their older names "
                        "(net_ppe -> plant_property_equipment_net, ...) so the "
                        "output matches workbooks built with older yfinance")
    p.add_argument("--resume", action="store_true",
                   help="skip symbols already in <out>.jsonl")
    p.add_argument("--sleep", type=float, default=0.3, metavar="SECONDS",
                   help="pause between tickers (default: 0.3)")
    p.add_argument("--retries", type=int, default=4,
                   help="retries per ticker, exponential backoff (default: 4)")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel downloads; keep it low (default: 1)")
    p.add_argument("--limit", type=int, help="only the first N symbols")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    tickers = read_tickers(args)
    if args.limit:
        tickers = tickers[:args.limit]

    out = Path(args.out)
    progress = out.with_suffix(out.suffix + ".jsonl")
    errors_path = out.with_suffix(out.suffix + ".errors.csv")

    rows, done = ([], set())
    if args.resume:
        rows, done = load_partial(progress)
        if done:
            print(f"resuming: {len(done)} symbol(s) already downloaded")
    pending = [t for t in tickers if t not in done]
    print(f"{len(pending)} symbol(s) to download "
          f"({args.statement}, {args.freq})")

    errors: list[dict] = []
    counter = {"n": 0}

    def work(symbol: str):
        try:
            fetched = fetch_one(symbol, args.statement, args.freq,
                                retries=args.retries,
                                legacy_names=args.legacy_names)
            if not fetched:
                errors.append({"Symbol": symbol, "error": "no data"})
            return symbol, fetched
        except Exception as exc:
            errors.append({"Symbol": symbol, "error": f"{type(exc).__name__}: {exc}"})
            return symbol, []

    mode = "a" if (args.resume and progress.exists()) else "w"
    with progress.open(mode) as log:
        def record(result):
            symbol, fetched = result
            counter["n"] += 1
            rows.extend(fetched)
            log.write(json.dumps({"symbol": symbol, "rows": fetched},
                                 default=str) + "\n")
            log.flush()
            if counter["n"] % 25 == 0 or counter["n"] == len(pending):
                print(f"  {counter['n']}/{len(pending)} "
                      f"({len(rows)} rows, {len(errors)} errors)", flush=True)

        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for result in pool.map(work, pending):
                    record(result)
        else:
            for symbol in pending:
                record(work(symbol))
                if args.sleep:
                    time.sleep(args.sleep)

    if not rows:
        raise SystemExit("nothing downloaded; check the symbols and the "
                         "errors file")

    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(subset=["Symbol", "period_ending"], keep="first")
    if before != len(df):
        print(f"dropped {before - len(df)} duplicate (Symbol, period_ending) row(s)")
    df = df.sort_values(["Symbol", "Metric"]).reset_index(drop=True)
    df = order_columns(df, args.columns_like)

    sheet = f"{args.statement}_{args.freq}"[:31]
    write_output(df, out, sheet)
    print(f"\nwrote {len(df)} rows x {len(df.columns)} columns to {out}")

    if errors:
        pd.DataFrame(errors).to_csv(errors_path, index=False)
        print(f"{len(errors)} symbol(s) failed, see {errors_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
