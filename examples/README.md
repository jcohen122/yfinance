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
