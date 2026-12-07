#!/usr/bin/env python3
"""
Bollinger Band "stretch & reject" screener for credit-spread candidates.

Setup (evaluated on the last COMPLETED daily bar):
  UPPER reject : High > upper band  AND  Close <= upper band   -> bear call credit spread
  LOWER reject : Low  < lower band  AND  Close >= lower band   -> bull put  credit spread

Every flagged ticker is scored against its own 5-year history of:
  * the same reject pattern            (the setup we actually want to trade)
  * closes outside the band            (the "price keeps going" counter-case)
  * all days                           (baseline, so we measure edge, not drift)

Nothing here uses information that would not have been known at the time of
each historical event (bands/ATR/trend are trailing; forward outcomes are only
used for events whose outcome window had already completed).

Not investment advice - this is a research filter, not a trade recommendation.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Install numpy, pandas and yfinance automatically if they are missing.
for _pkg in ("numpy", "pandas", "yfinance"):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", _pkg])

import numpy as np
import pandas as pd

HORIZONS = (1, 3, 5, 10)  # trading days forward
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
DEFAULT_TICKERS_FILE = Path(__file__).resolve().parent.parent / "knowledge" / "tickers.txt"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def fetch_ohlc(tickers: list[str], period: str = "5y") -> dict[str, pd.DataFrame]:
    """Daily split/dividend-adjusted OHLCV per ticker from yfinance."""
    import yfinance as yf

    raw = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    for t in tickers:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
        if not df.empty:
            out[t] = df
    return out


def synthetic_ohlc(tickers: list[str], n: int = 1260, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Offline demo data (random walk w/ mild mean reversion). For testing only."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=n)
    out = {}
    for t in tickers:
        x = np.zeros(n)
        x[0] = np.log(100)
        trend = 0.0004
        for i in range(1, n):
            dev = x[i - 1] - x[max(0, i - 20) : i].mean()
            x[i] = x[i - 1] + trend - 0.05 * dev + rng.normal(0, 0.013)
        c = np.exp(x)
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
        spread = np.abs(rng.normal(0, 0.008, n)) * c
        h = np.maximum(o, c) + spread
        l = np.minimum(o, c) - np.abs(rng.normal(0, 0.008, n)) * c
        out[t] = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 1e6}, index=idx)
    return out


def drop_partial_bar(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Drop today's bar if the US market hasn't closed yet (it isn't a close yet)."""
    try:
        now = pd.Timestamp.now(tz="America/New_York")
    except Exception:
        return df, False
    last = df.index[-1]
    last = last.tz_localize(None) if getattr(last, "tzinfo", None) else last
    if last.normalize() == now.tz_localize(None).normalize() and (now.hour, now.minute) < (16, 5):
        return df.iloc[:-1], True
    return df, False


# --------------------------------------------------------------------------- #
# Indicators & events
# --------------------------------------------------------------------------- #
def add_indicators(df: pd.DataFrame, window: int, k: float) -> pd.DataFrame:
    d = df.copy()
    d["mid"] = d["Close"].rolling(window).mean()
    sd = d["Close"].rolling(window).std(ddof=0)
    d["upper"] = d["mid"] + k * sd
    d["lower"] = d["mid"] - k * sd
    d["pctb"] = (d["Close"] - d["lower"]) / (d["upper"] - d["lower"])
    d["bw"] = (d["upper"] - d["lower"]) / d["mid"]
    d["bw_pct"] = d["bw"].rolling(252, min_periods=60).rank(pct=True)
    pc = d["Close"].shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["sma200"] = d["Close"].rolling(200).mean()
    d["uptrend"] = (d["Close"] > d["sma200"]).astype(float).where(d["sma200"].notna())  # 1/0/NaN
    # extent of the pierce, in ATRs
    d["over_atr_up"] = (d["High"] - d["upper"]) / d["atr"]
    d["over_atr_dn"] = (d["lower"] - d["Low"]) / d["atr"]
    # flags
    d["up_reject"] = (d["High"] > d["upper"]) & (d["Close"] <= d["upper"])
    d["dn_reject"] = (d["Low"] < d["lower"]) & (d["Close"] >= d["lower"])
    d["up_close_out"] = d["Close"] > d["upper"]
    d["dn_close_out"] = d["Close"] < d["lower"]
    return d


def forward_outcomes(d: pd.DataFrame, side: int, h: int) -> pd.DataFrame:
    """
    Per-bar forward outcomes for a fade of `side` (+1 = fade the top, -1 = fade the bottom).
      rev_ret : signed return in the mean-reversion direction (positive = price moved back)
      reverted: rev_ret > 0
      hold    : the signal bar's extreme (High for top, Low for bottom) was NOT breached in the
                next h bars - proxy for a short strike parked at the pierce extreme surviving.
      touch_mid: price traded back to the 20d mean within h bars.
    """
    c, hi, lo = d["Close"], d["High"], d["Low"]
    fwd_c = c.shift(-h)
    rev_ret = -side * (fwd_c / c - 1.0)
    # rolling max/min over the NEXT h bars (t+1 .. t+h)
    nxt_hi = hi[::-1].rolling(h, min_periods=h).max()[::-1].shift(-1)
    nxt_lo = lo[::-1].rolling(h, min_periods=h).min()[::-1].shift(-1)
    if side > 0:
        hold = nxt_hi <= hi
        touch = nxt_lo <= d["mid"]
    else:
        hold = nxt_lo >= lo
        touch = nxt_hi >= d["mid"]
    valid = fwd_c.notna() & nxt_hi.notna()
    res = pd.DataFrame(
        {
            "rev_ret": rev_ret,
            "reverted": (rev_ret > 0).astype(float),
            "hold": hold.astype(float),
            "touch_mid": touch.astype(float),
        },
        index=d.index,
    )
    return res.where(valid)


def decluster(flags: pd.Series, gap: int) -> pd.Series:
    """Keep an event only if >= gap bars after the previously kept one (avoid overlapping windows)."""
    pos = np.flatnonzero(flags.to_numpy())
    keep, last = [], -10**9
    for p in pos:
        if p - last >= gap:
            keep.append(p)
            last = p
    out = np.zeros(len(flags), dtype=bool)
    out[keep] = True
    return pd.Series(out, index=flags.index)


# --------------------------------------------------------------------------- #
# Stats & score
# --------------------------------------------------------------------------- #
@dataclass
class Stat:
    n: int
    reverted: float
    hold: float
    touch_mid: float
    mean_rev_ret: float
    t_stat: float

    @staticmethod
    def of(res: pd.DataFrame) -> "Stat":
        r = res.dropna()
        n = len(r)
        if n == 0:
            return Stat(0, np.nan, np.nan, np.nan, np.nan, np.nan)
        sd = r["rev_ret"].std(ddof=1) if n > 1 else np.nan
        t = r["rev_ret"].mean() / (sd / np.sqrt(n)) if n > 1 and sd and sd > 0 else np.nan
        return Stat(n, r["reverted"].mean(), r["hold"].mean(), r["touch_mid"].mean(), r["rev_ret"].mean(), t)


def shrink(p: float, n: int, base: float, k: float = 10.0) -> float:
    """Pull a small-sample rate toward the baseline (k pseudo-observations)."""
    if n == 0 or np.isnan(p):
        return base
    return (p * n + base * k) / (n + k)


def score_setup(ev: Stat, ev_regime: Stat, base: Stat) -> tuple[float, str]:
    """
    0-100. 50 = no edge vs. that ticker's own baseline.
    Edge = shrunk(hold rate) - baseline hold rate, and shrunk(reversion rate) - baseline reversion
    rate, averaged; +10 points of edge ~ +25 score. If enough same-regime events exist, they get
    half the weight.
    """

    def edge(s: Stat) -> float:
        h = shrink(s.hold, s.n, base.hold) - base.hold
        r = shrink(s.reverted, s.n, base.reverted) - base.reverted
        return (h + r) / 2

    e = edge(ev)
    if ev_regime.n >= 8:
        e = 0.5 * e + 0.5 * edge(ev_regime)
    score = float(np.clip(50 + 250 * e, 0, 100))
    label = "FAVORABLE" if score >= 62 else "NEUTRAL" if score >= 48 else "CAUTION"
    return score, label


# --------------------------------------------------------------------------- #
# Per-ticker analysis
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    ticker: str
    date: pd.Timestamp
    side: str  # "UPPER" / "LOWER"
    close: float
    level: float  # band that was pierced
    extreme: float  # signal-day high/low
    over_atr: float
    pctb: float
    uptrend: float
    bw_pct: float
    score: float
    label: str
    reject: dict  # horizon -> Stat
    regime: dict
    close_out: dict
    base: dict
    primary_h: int


def analyse(ticker: str, raw: pd.DataFrame, window: int, k: float, primary_h: int, lookback_bars: int) -> tuple[list[Candidate], dict]:
    d = add_indicators(raw, window, k)
    n = len(d)
    info = {"outside": None}
    cands: list[Candidate] = []
    gap = primary_h

    for side, name, rej_col, out_col, level_col, ext_col, over_col in (
        (+1, "UPPER", "up_reject", "up_close_out", "upper", "High", "over_atr_up"),
        (-1, "LOWER", "dn_reject", "dn_close_out", "lower", "Low", "over_atr_dn"),
    ):
        fwd = {h: forward_outcomes(d, side, h) for h in HORIZONS}
        rej_ev = decluster(d[rej_col].fillna(False), gap)
        out_ev = decluster(d[out_col].fillna(False), gap)
        # signals to report: reject flagged in the last `lookback_bars` bars (incl. last bar)
        sig_idx = [i for i in range(n - lookback_bars, n) if i >= 0 and bool(d[rej_col].iloc[i])]
        if d[out_col].iloc[-1] and info["outside"] is None:
            info["outside"] = name

        for i in sig_idx:
            # only events whose outcome window had completed by bar i (no look-ahead)
            def known(ev: pd.Series, h: int) -> pd.Series:
                m = ev.copy()
                m.iloc[max(0, i - h + 1) :] = False
                return m

            trend_now = d["uptrend"].iloc[i]
            rejs, regs, outs, bases = {}, {}, {}, {}
            for h in HORIZONS:
                m_rej = known(d[rej_col].fillna(False) & rej_ev, h)
                m_out = known(d[out_col].fillna(False) & out_ev, h)
                m_base = pd.Series(False, index=d.index)
                m_base.iloc[: max(0, i - h + 1)] = True
                m_base &= d["atr"].notna() & d["sma200"].notna()
                rejs[h] = Stat.of(fwd[h][m_rej])
                outs[h] = Stat.of(fwd[h][m_out])
                bases[h] = Stat.of(fwd[h][m_base])
                if not np.isnan(trend_now):
                    same = d["uptrend"] == trend_now
                    regs[h] = Stat.of(fwd[h][m_rej & same])
                else:
                    regs[h] = Stat(0, np.nan, np.nan, np.nan, np.nan, np.nan)
            score, label = score_setup(rejs[primary_h], regs[primary_h], bases[primary_h])
            row = d.iloc[i]
            cands.append(
                Candidate(
                    ticker=ticker,
                    date=d.index[i],
                    side=name,
                    close=row["Close"],
                    level=row[level_col],
                    extreme=row[ext_col],
                    over_atr=row[over_col],
                    pctb=row["pctb"],
                    uptrend=row["uptrend"],
                    bw_pct=row["bw_pct"],
                    score=score,
                    label=label,
                    reject=rejs,
                    regime=regs,
                    close_out=outs,
                    base=bases,
                    primary_h=primary_h,
                )
            )
    return cands, info


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
USE_COLOR = sys.stdout.isatty()


def c(txt: str, code: str) -> str:
    return f"\033[{code}m{txt}\033[0m" if USE_COLOR else txt


def pct(x: float, d: int = 0) -> str:
    return "  -  " if x is None or np.isnan(x) else f"{x * 100:.{d}f}%"


def fmt_stat_row(label: str, stats: dict, base: dict, attr: str, delta_ok: bool = True) -> str:
    cells = []
    for h in HORIZONS:
        s, b = stats[h], base[h]
        v = getattr(s, attr)
        if s.n == 0 or np.isnan(v):
            cells.append(f"{'-':>12}")
            continue
        if not delta_ok:  # baseline not meaningful (every day is near its own mean)
            cells.append(f"{v * 100:5.0f}%")
            continue
        delta = (v - getattr(b, attr)) * 100
        cells.append(f"{v * 100:5.0f}% ({delta:+3.0f})")
    return f"    {label:<28}" + " ".join(f"{x:>12}" for x in cells)


def print_candidate(cd: Candidate) -> None:
    arrow = "▲ upper" if cd.side == "UPPER" else "▼ lower"
    spread = "CALL credit spread (bearish/neutral)" if cd.side == "UPPER" else "PUT credit spread (bullish/neutral)"
    colr = {"FAVORABLE": "32", "NEUTRAL": "33", "CAUTION": "31"}[cd.label]
    trend = "above" if cd.uptrend == 1 else "below" if cd.uptrend == 0 else "n/a"
    print(
        f"\n{c(cd.ticker, '1')}  {cd.date.date()}  {arrow} band reject   "
        f"score {c(f'{cd.score:.0f}/100 {cd.label}', colr)}"
    )
    print(
        f"  close {cd.close:.2f} | band {cd.level:.2f} | {cd.side.lower()} extreme {cd.extreme:.2f} "
        f"(pierced by {cd.over_atr:.2f} ATR) | %B {cd.pctb:.2f} | {trend} 200d SMA | band-width pctile {pct(cd.bw_pct)}"
    )
    print(f"  idea: {spread}; short strike at/beyond {cd.extreme:.2f}")
    print(f"  history (value, and vs. all-days baseline in parentheses, pts):")
    hdr = "    " + f"{'':<28}" + " ".join(f"{f'{h}d fwd':>12}" for h in HORIZONS)
    print(hdr)
    for title, key, d_ in (
        ("SAME PATTERN (reject)", "reject", cd.reject),
        ("  ...same trend regime", "regime", cd.regime),
        ("CLOSED OUTSIDE band", "close_out", cd.close_out),
    ):
        ns = "/".join(str(d_[h].n) for h in (HORIZONS[0], cd.primary_h))
        print(f"  {title}  [n={d_[cd.primary_h].n}]")
        print(fmt_stat_row("price reverted", d_, cd.base, "reverted"))
        print(fmt_stat_row("strike held (extreme intact)", d_, cd.base, "hold"))
        print(fmt_stat_row("touched 20d mean", d_, cd.base, "touch_mid", False))
    ph = cd.primary_h
    r, o, b = cd.reject[ph], cd.close_out[ph], cd.base[ph]
    verdict = []
    if r.n and o.n and not np.isnan(r.hold) and not np.isnan(o.hold):
        verdict.append(
            f"reject events held {pct(r.hold)} vs closed-outside {pct(o.hold)} vs baseline {pct(b.hold)} ({ph}d)"
        )
    if r.n < 10:
        verdict.append(c(f"thin sample (n={r.n}) - treat score loosely", "33"))
    if verdict:
        print("  note: " + "; ".join(verdict))


def strategy_of(cd: Candidate) -> str:
    return "CALL credit spread" if cd.side == "UPPER" else "PUT credit spread"


def summary_rows(cands: list[Candidate]) -> list[dict]:
    """One row per candidate, ranked by score. Shared by the terminal table and the summary CSV."""
    rows = []
    for cd in sorted(cands, key=lambda x: -x.score):
        r = cd.reject[cd.primary_h]
        rows.append(
            {
                "ticker": cd.ticker,
                "date": cd.date.date().isoformat(),
                "side": cd.side,
                "strategy": strategy_of(cd),
                "short_strike": round(float(cd.extreme), 2),  # call: at/above this; put: at/below this
                "close": round(float(cd.close), 2),
                "score": round(cd.score),
                "label": cd.label,
                "n_reject": r.n,
                "hold_pct": None if np.isnan(r.hold) else round(r.hold * 100),
                "reverted_pct": None if np.isnan(r.reverted) else round(r.reverted * 100),
                "atr_over": round(float(cd.over_atr), 2),
            }
        )
    return rows


def print_summary(cands: list[Candidate]) -> None:
    rows = summary_rows(cands)
    w = 100
    print("\n" + "=" * w)
    print(
        f"{'TICKER':<8}{'DATE':<12}{'SIDE':<7}{'STRATEGY':<20}{'SHORT STRIKE':>13}{'SCORE':>6}  {'LABEL':<10}"
        f"{'n':>4}{'hold%':>7}{'rev%':>6}{'ATRover':>8}"
    )
    print("-" * w)
    for r in rows:
        strike = f"{'>=' if r['side'] == 'UPPER' else '<='} {r['short_strike']:.2f}"
        hold = "-" if r["hold_pct"] is None else f"{r['hold_pct']}%"
        rev = "-" if r["reverted_pct"] is None else f"{r['reverted_pct']}%"
        print(
            f"{r['ticker']:<8}{r['date']:<12}{r['side']:<7}{r['strategy']:<20}{strike:>13}{r['score']:>6}  {r['label']:<10}"
            f"{r['n_reject']:>4}{hold:>7}{rev:>6}{r['atr_over']:>8.2f}"
        )
    print("=" * w)


def full_rows(cands: list[Candidate]) -> list[dict]:
    """Everything we computed for each candidate: setup details + every stat for every horizon/group."""
    rows = []
    for cd in sorted(cands, key=lambda x: -x.score):
        row = {
            "ticker": cd.ticker,
            "date": cd.date.date().isoformat(),
            "side": cd.side,
            "strategy": strategy_of(cd),
            "short_strike": float(cd.extreme),
            "close": float(cd.close),
            "band_level": float(cd.level),
            "pierce_atr": float(cd.over_atr),
            "pct_b": float(cd.pctb),
            "above_200d_sma": cd.uptrend,
            "band_width_pctile": float(cd.bw_pct),
            "score": float(cd.score),
            "label": cd.label,
            "score_horizon": cd.primary_h,
        }
        for group, stats in (("reject", cd.reject), ("regime", cd.regime), ("close_out", cd.close_out), ("baseline", cd.base)):
            for h in HORIZONS:
                st = stats[h]
                p = f"{group}_{h}d_"
                row[p + "n"] = st.n
                row[p + "reverted"] = st.reverted
                row[p + "hold"] = st.hold
                row[p + "touch_mid"] = st.touch_mid
                row[p + "mean_rev_ret"] = st.mean_rev_ret
                row[p + "t_stat"] = st.t_stat
        rows.append(row)
    return rows


def save_csvs(cands: list[Candidate], as_of: pd.Timestamp) -> list[Path]:
    OUTPUT_DIR.mkdir(exist_ok=True)
    tag = as_of.date().isoformat()
    paths = []
    for name, rows in (("summary", summary_rows(cands)), ("all_data", full_rows(cands))):
        p = OUTPUT_DIR / f"{name}_{tag}.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def load_tickers(args) -> list[str]:
    if args.tickers:
        raw = args.tickers
    else:
        f = Path(args.file)
        if not f.exists():
            sys.exit(f"No tickers given and {f} not found.")
        raw = [ln.split("#")[0].strip() for ln in f.read_text().splitlines()]
    seen, out = set(), []
    for t in raw:
        t = t.strip().upper()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Bollinger-band reject screener for credit-spread setups.")
    p.add_argument("tickers", nargs="*", help="Tickers (default: read tickers.txt)")
    p.add_argument("-f", "--file", default=str(DEFAULT_TICKERS_FILE), help="Ticker file, one per line")
    p.add_argument("--window", type=int, default=20, help="BB moving-average window (default 20)")
    p.add_argument("--std", type=float, default=2.0, help="BB width in std devs (default 2)")
    p.add_argument("--horizon", type=int, default=5, choices=HORIZONS, help="Primary holding horizon in trading days for the score (default 5)")
    p.add_argument("--recent", type=int, default=1, help="Report rejects from the last N bars (default 1 = latest bar only)")
    p.add_argument("--period", default="5y", help="yfinance period (default 5y)")
    p.add_argument("--include-partial", action="store_true", help="Keep today's bar even if the market hasn't closed")
    p.add_argument("--demo", action="store_true", help="Use synthetic data (offline test of the pipeline)")
    a = p.parse_args()

    tickers = load_tickers(a)
    print(f"Screening {len(tickers)} tickers | BB({a.window},{a.std}) | score horizon {a.horizon}d | {a.period} daily history")
    data = synthetic_ohlc(tickers) if a.demo else fetch_ohlc(tickers, a.period)
    if a.demo:
        print(c("DEMO MODE: synthetic data, results are meaningless.", "31"))

    missing = [t for t in tickers if t not in data]
    if missing:
        print(c(f"No data for: {', '.join(missing)}", "31"))
    if not data:
        sys.exit("No data downloaded (check network / ticker symbols).")

    all_c: list[Candidate] = []
    outside: list[str] = []
    for t in tickers:
        if t not in data:
            continue
        df = data[t]
        if not a.include_partial and not a.demo:
            df, dropped = drop_partial_bar(df)
            if dropped and t == next(iter(data)):
                print(c("Note: today's session isn't closed - using the prior completed bar (--include-partial to override).", "33"))
        if len(df) < max(a.window, 200) + 30:
            print(c(f"{t}: only {len(df)} bars, skipping.", "33"))
            continue
        cands, info = analyse(t, df, a.window, a.std, a.horizon, a.recent)
        all_c += cands
        if info["outside"] and not any(cd.ticker == t and cd.date == df.index[-1] for cd in cands):
            outside.append(f"{t} ({info['outside'].lower()})")

    last = max(d.index[-1] for d in data.values())
    print(f"Latest bar in data: {last.date()}")
    if not all_c:
        print("\nNo band-reject setups.")
    else:
        for cd in sorted(all_c, key=lambda x: -x.score):
            print_candidate(cd)
        print_summary(all_c)
        for p in save_csvs(all_c, last):
            print(f"Saved {p}")
    if outside:
        print("\nClosed OUTSIDE the band on the latest bar (not a reject; breakout/continuation risk): " + ", ".join(outside))
    print("\nScore: 50 = no edge vs this ticker's own baseline; edge measured on 'strike held' + 'price reverted'.")
    print("Events are de-clustered (>= horizon bars apart). Historical stats are not a forecast; check IV/liquidity/earnings before trading.")


if __name__ == "__main__":
    main()
