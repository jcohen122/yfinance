#!/usr/bin/env python
"""
Correlation matrix of market variables against Simple Moving Averages (SMA).

Downloads OHLCV data with yfinance, builds a table of variables (price,
volume, returns, volatility, RSI, distance to each SMA, ...) together with a
SMA for every requested window, and reports how those variables correlate
with each other and, in particular, with each SMA.

Usage
-----
    python examples/sma_correlation.py AAPL
    python examples/sma_correlation.py AAPL MSFT --period 5y --sma 20 50 200
    python examples/sma_correlation.py AAPL --on change --method spearman
    python examples/sma_correlation.py AAPL --plot heatmap.png --csv corr.csv

Note on interpretation
----------------------
Correlating raw price *levels* against a SMA of the same price always yields
values close to 1: both series share the same trend, so the number says very
little. Use ``--on change`` (correlation of percentage changes, the default is
``level``) or the stationary variables produced here (returns, distance to the
SMA, volatility, RSI) when you want a correlation that is actually meaningful.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # running from a checkout without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import yfinance as yf

DEFAULT_SMA_WINDOWS = (20, 50, 200)


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_variables(ohlcv: pd.DataFrame,
                    sma_windows=DEFAULT_SMA_WINDOWS) -> pd.DataFrame:
    """Build the variable table used to compute the correlation matrix.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        Single-ticker OHLCV frame, as returned by ``yf.Ticker(...).history()``
        (columns ``Open``, ``High``, ``Low``, ``Close``, ``Volume``).
    sma_windows : iterable of int
        Windows used for the simple moving averages.

    Returns
    -------
    pd.DataFrame
        One column per variable, indexed by date.
    """
    df = ohlcv.copy()
    df.columns = [str(c).title() for c in df.columns]
    missing = {"Open", "High", "Low", "Close", "Volume"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns in the input data: {sorted(missing)}")

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    out = pd.DataFrame(index=df.index)
    out["Close"] = close
    out["Open"] = df["Open"].astype(float)
    out["High"] = high
    out["Low"] = low
    out["Volume"] = volume

    # Stationary variables: these are the ones worth correlating.
    out["Return"] = close.pct_change()
    out["Range"] = (high - low) / close
    out["Volatility_20"] = out["Return"].rolling(20).std()
    out["Volume_Change"] = volume.pct_change()
    out["RSI_14"] = rsi(close)

    for window in sma_windows:
        sma = close.rolling(window).mean()
        out[f"SMA_{window}"] = sma
        # % distance between the price and its SMA
        out[f"Dist_SMA_{window}"] = close / sma - 1
        # slope of the SMA (its own rate of change)
        out[f"Slope_SMA_{window}"] = sma.pct_change()

    return out


def correlation_matrix(variables: pd.DataFrame,
                       method: str = "pearson",
                       on: str = "level") -> pd.DataFrame:
    """Correlation matrix of the variable table.

    Parameters
    ----------
    variables : pd.DataFrame
        Output of :func:`build_variables`.
    method : {'pearson', 'spearman', 'kendall'}
        Correlation coefficient.
    on : {'level', 'change'}
        ``level`` correlates the variables as they are; ``change`` correlates
        their percentage change, which removes the shared trend that otherwise
        pushes every price/SMA pair to ~1.
    """
    if on not in ("level", "change"):
        raise ValueError("`on` must be 'level' or 'change'")

    data = variables
    if on == "change":
        data = data.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    data = data.dropna(how="all", axis=1).dropna()
    if data.empty:
        raise ValueError("not enough data left after dropping NaNs; "
                         "use a longer period or smaller SMA windows")
    return data.corr(method=method)


def sma_correlations(corr: pd.DataFrame) -> pd.DataFrame:
    """Slice of the matrix with every variable against each SMA column."""
    sma_cols = [c for c in corr.columns if c.startswith("SMA_")]
    others = [c for c in corr.index if c not in sma_cols]
    return corr.loc[others, sma_cols]


def download(ticker: str, period: str, interval: str,
             auto_adjust: bool = True) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval=interval,
                                   auto_adjust=auto_adjust)
    if df.empty:
        raise ValueError(f"no data returned for {ticker!r} "
                         f"(period={period}, interval={interval})")
    return df


def plot_heatmap(corr: pd.DataFrame, path: str, title: str) -> None:
    """Save the correlation matrix as a heatmap (requires matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is required for --plot: pip install matplotlib")

    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * n), max(5, 0.55 * n)))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")

    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), corr.index, fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)

    for i in range(n):
        for j in range(n):
            value = corr.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(value) > 0.6 else "black")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tickers", nargs="+", help="ticker symbol(s), e.g. AAPL MSFT")
    p.add_argument("--period", default="2y", help="history period (default: 2y)")
    p.add_argument("--interval", default="1d", help="bar interval (default: 1d)")
    p.add_argument("--sma", type=int, nargs="+", default=list(DEFAULT_SMA_WINDOWS),
                   metavar="N", help="SMA windows (default: 20 50 200)")
    p.add_argument("--method", default="pearson",
                   choices=["pearson", "spearman", "kendall"],
                   help="correlation coefficient (default: pearson)")
    p.add_argument("--on", default="level", choices=["level", "change"],
                   help="correlate levels or percentage changes (default: level)")
    p.add_argument("--csv", metavar="PATH",
                   help="write the full matrix to a CSV file "
                        "(one file per ticker, suffixed when several)")
    p.add_argument("--plot", metavar="PATH",
                   help="save a heatmap PNG (one file per ticker, suffixed "
                        "when several)")
    p.add_argument("--no-auto-adjust", action="store_true",
                   help="do not adjust prices for splits/dividends")
    return p.parse_args(argv)


def _suffixed(path: str, ticker: str, several: bool) -> str:
    if not several:
        return path
    stem, dot, ext = path.rpartition(".")
    return f"{stem}_{ticker}{dot}{ext}" if dot else f"{path}_{ticker}"


def main(argv=None) -> int:
    args = parse_args(argv)
    several = len(args.tickers) > 1

    for ticker in args.tickers:
        ohlcv = download(ticker, args.period, args.interval,
                         auto_adjust=not args.no_auto_adjust)
        variables = build_variables(ohlcv, args.sma)
        corr = correlation_matrix(variables, method=args.method, on=args.on)

        title = (f"{ticker} - {args.method} correlation ({args.on}), "
                 f"{args.period}/{args.interval}")
        print(f"\n=== {title} ===")
        with pd.option_context("display.width", 200,
                               "display.max_columns", None):
            print(corr.round(3))
            print("\n--- variables vs SMA ---")
            print(sma_correlations(corr).round(3))

        if args.csv:
            path = _suffixed(args.csv, ticker, several)
            corr.to_csv(path)
            print(f"\nmatrix written to {path}")
        if args.plot:
            path = _suffixed(args.plot, ticker, several)
            plot_heatmap(corr, path, title)
            print(f"heatmap written to {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
