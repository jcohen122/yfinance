# Examples

Standalone scripts built on top of `yfinance`. They are not part of the
package; run them directly from a checkout or after `pip install yfinance`.

## `sma_correlation.py`

Correlation matrix between market variables (price, volume, returns,
volatility, RSI, distance to each SMA, SMA slope) and simple moving averages.

```bash
pip install pandas numpy matplotlib   # matplotlib only needed for --plot

python examples/sma_correlation.py AAPL
python examples/sma_correlation.py AAPL MSFT --period 5y --sma 20 50 200
python examples/sma_correlation.py AAPL --on change --method spearman
python examples/sma_correlation.py AAPL --csv corr.csv --plot corr.png
```

Options: `--period`, `--interval`, `--sma N [N ...]`, `--method
{pearson,spearman,kendall}`, `--on {level,change}`, `--csv`, `--plot`,
`--no-auto-adjust`.

The script prints the full matrix plus a slice of every variable against each
`SMA_N` column.

**Careful with `--on level`** (the default): correlating raw prices against a
SMA of the same price is close to 1 by construction — both series carry the
same trend. Use `--on change` (correlation of percentage changes) or read the
stationary rows (`Return`, `Dist_SMA_N`, `Slope_SMA_N`, `Volatility_20`,
`RSI_14`) for a number that actually means something.

The building blocks are importable too:

```python
from examples.sma_correlation import build_variables, correlation_matrix, sma_correlations

variables = build_variables(ohlcv_dataframe, sma_windows=(20, 50, 200))
corr = correlation_matrix(variables, method="pearson", on="change")
print(sma_correlations(corr))
```

## `bulk_fundamentals.py`

Bulk download of fundamentals (balance sheet, income statement, cash flow) for
thousands of tickers into a single wide table: one row per
`(Symbol, Metric, period_ending)`, one column per reported field in
snake_case. `Metric` is the period index — 0 is the most recent period.

```bash
pip install yfinance pandas openpyxl

# a few tickers
python examples/bulk_fundamentals.py AAPL MSFT --out out.xlsx

# thousands, from a text file (one symbol per line)
python examples/bulk_fundamentals.py --tickers-file symbols.txt --out bs.xlsx

# reuse the symbols and column layout of a previous workbook
python examples/bulk_fundamentals.py --from-excel old.xlsx --columns-like old.xlsx \
    --legacy-names --resume --out new.xlsx

# quarterly cash flow instead of the annual balance sheet
python examples/bulk_fundamentals.py --tickers-file symbols.txt \
    --statement cashflow --freq quarterly --out cf.xlsx
```

Key behaviour:

- **Resumable.** Every ticker is appended to `<out>.jsonl` as soon as it
  completes. If the run dies (rate limit, network, Ctrl-C), rerun with
  `--resume` and only the missing symbols are fetched.
- **Retries** with exponential backoff per ticker (`--retries`), plus
  `--sleep` between tickers. Yahoo throttles bulk scraping hard; keep
  `--workers` at 1-4.
- **Failures are recorded**, not fatal: `<out>.errors.csv` lists every symbol
  that errored or returned nothing.
- **Duplicates dropped** on `(Symbol, period_ending)`.
- `--legacy-names` maps renamed fields back to the older yfinance names
  (`net_ppe` → `plant_property_equipment_net`, `current_assets` →
  `total_current_assets`, `inventory` → `inventories`, `stockholders_equity` →
  `total_common_equity`, ...) so new runs land in the same columns as older
  exports; `--columns-like FILE` keeps that file's column order.
