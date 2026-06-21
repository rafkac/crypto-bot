#!/usr/bin/env python3
"""
Event-driven backtester + walk-forward harness for the Crypto Trend Bot.

Why this exists: the original backtest_portfolio() in crypto_trend_bot_expert.py
has correctness bugs — it only books a position's entry-bar return plus a lump exit
return, never marking the position to market on the bars in between, and it uses
random funding. Its equity curve is therefore not a trustworthy measure of edge.

This module rebuilds it properly:
- Per-position state machine: enter, mark-to-market every bar, ATR trailing stop,
  exit on stop-hit (filled at the stop level with slippage) or signal flip.
- Intrabar stop fills using the bar's high/low, not just the close.
- Real fee + slippage costs applied on every fill.
- Realistic position sizing via the same RiskManager used live.
- Walk-forward evaluation: the strategy is only ever measured on data it did not
  "see" when its (fixed) parameters were chosen, approximating live deployment.

Run:  python backtest_engine.py            # single full-history pass
      python backtest_engine.py --walk     # walk-forward
"""

import argparse
import logging

import numpy as np
import pandas as pd

from crypto_trend_bot_expert import (
    Config,
    RiskManager,
    compute_ema,
    calculate_atr,
    load_real_data_if_available,
    generate_synthetic_ohlcv,
    ensure_dir,
)

logger = logging.getLogger(__name__)


def compute_signal_frame(df, cfg):
    """Dual-EMA + ATR-normalized trend-strength signal, lagged one bar (no lookahead)."""
    close = df["close"]
    ema_fast = compute_ema(close, cfg.EMA_FAST)
    ema_slow = compute_ema(close, cfg.EMA_SLOW)
    atr = calculate_atr(df, cfg.ATR_PERIOD)

    long_cond = (close > ema_slow) & (ema_fast > ema_slow)
    short_cond = (close < ema_slow) & (ema_fast < ema_slow)
    strength = (close - ema_slow).abs() / atr.replace(0, np.nan)
    strong = strength > cfg.TREND_STRENGTH_THRESHOLD

    sig = pd.Series(0, index=close.index)
    sig[long_cond & strong] = 1
    sig[short_cond & strong] = -1
    # Act on the *next* bar's open: shift the signal forward by one to avoid using
    # a bar's own close to trade within that same bar.
    return sig.shift(1).fillna(0), atr


class EventBacktester:
    """Single-pass, mark-to-market portfolio backtest with per-position stops."""

    def __init__(self, data, cfg=None):
        self.cfg = cfg or Config()
        self.rm = RiskManager(self.cfg)
        self.data = data
        self.trades = []

    def _slip(self, price, side):
        """Apply slippage in the adverse direction for a fill."""
        s = self.cfg.SLIPPAGE_BPS / 10000.0
        return price * (1 + s) if side == "buy" else price * (1 - s)

    def run(self, start=None, end=None):
        cfg = self.cfg
        # Align all assets on a common date index.
        common = None
        sigs, atrs = {}, {}
        for a in cfg.ASSETS:
            df = self.data[a]
            if start is not None:
                df = df[df.index >= start]
            if end is not None:
                df = df[df.index < end]
            sig, atr = compute_signal_frame(df, cfg)
            sigs[a], atrs[a] = sig, atr
            common = df.index if common is None else common.intersection(df.index)

        equity = cfg.INITIAL_CAPITAL
        peak = equity
        max_dd = 0.0
        curve = []
        # pos[a] = dict(direction, entry, amount, stop)
        pos = {}
        rets = []

        for date in common:
            day_pnl = 0.0
            for a in cfg.ASSETS:
                df = self.data[a]
                bar = df.loc[date]
                o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
                atr = atrs[a].get(date, np.nan)
                sig = int(sigs[a].get(date, 0))

                p = pos.get(a)

                # --- manage an open position -------------------------------
                if p is not None:
                    d = p["direction"]
                    # Trail the stop using this bar's ATR (favorable direction only).
                    if not np.isnan(atr):
                        p["stop"] = self.rm.update_trailing_stop(
                            p["entry"], c, atr, d, p["stop"]
                        )
                    # Intrabar stop check: long stopped if low <= stop; short if high >= stop.
                    stop_hit = (d > 0 and l <= p["stop"]) or (d < 0 and h >= p["stop"])
                    flip = sig != 0 and sig != d

                    if stop_hit or flip:
                        exit_px = p["stop"] if stop_hit else c
                        exit_px = self._slip(exit_px, "sell" if d > 0 else "buy")
                        pnl = (exit_px - p["entry"]) * d * p["amount"]
                        fee = abs(exit_px * p["amount"]) * cfg.FEE_RATE
                        day_pnl += pnl - fee
                        self.trades.append({
                            "asset": a, "direction": d, "entry": p["entry"],
                            "exit": exit_px, "pnl": pnl - fee,
                            "reason": "stop" if stop_hit else "flip",
                        })
                        pos.pop(a)
                        p = None
                    else:
                        # Mark-to-market the open position on this bar.
                        day_pnl += (c - p["mark"]) * d * p["amount"]
                        p["mark"] = c

                # --- consider a new entry ----------------------------------
                if p is None and sig != 0 and not np.isnan(atr) and atr > 0:
                    notional = self.rm.calculate_position_size(equity, c, atr, sig)
                    if notional and abs(notional) > 0:
                        amount = abs(notional) / c
                        entry_px = self._slip(c, "buy" if sig > 0 else "sell")
                        fee = abs(entry_px * amount) * cfg.FEE_RATE
                        day_pnl -= fee
                        stop0 = (entry_px - atr * cfg.ATR_MULTIPLIER_STOP if sig > 0
                                 else entry_px + atr * cfg.ATR_MULTIPLIER_STOP)
                        pos[a] = {
                            "direction": sig, "entry": entry_px, "amount": amount,
                            "stop": stop0, "mark": c,
                        }

            equity += day_pnl
            rets.append(day_pnl / (equity - day_pnl) if (equity - day_pnl) > 0 else 0.0)
            curve.append(equity)
            peak = max(peak, equity)
            if peak > 0:
                max_dd = max(max_dd, (peak - equity) / peak)

        curve = pd.Series(curve, index=common)
        rets = pd.Series(rets, index=common)
        return curve, rets, max_dd


def metrics_from(curve, rets, max_dd, cfg):
    if len(curve) < 2:
        return {"error": "insufficient data"}
    total = curve.iloc[-1] / cfg.INITIAL_CAPITAL - 1
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 0.01)
    cagr = (curve.iloc[-1] / cfg.INITIAL_CAPITAL) ** (1 / years) - 1
    sharpe = (rets.mean() / rets.std() * np.sqrt(365)) if rets.std() > 0 else 0.0
    dstd = rets[rets < 0].std()
    sortino = (rets.mean() / dstd * np.sqrt(365)) if dstd and dstd > 0 else 0.0
    calmar = cagr / max_dd if max_dd > 0 else 0.0
    return {
        "Total Return": f"{total*100:.1f}%",
        "CAGR": f"{cagr*100:.1f}%",
        "Sharpe": f"{sharpe:.2f}",
        "Sortino": f"{sortino:.2f}",
        "Max Drawdown": f"{max_dd*100:.1f}%",
        "Calmar": f"{calmar:.2f}",
        "Final Equity": f"${curve.iloc[-1]:,.0f}",
        "_cagr": cagr, "_sharpe": sharpe, "_maxdd": max_dd,
    }


def walk_forward(data, cfg, n_folds=5):
    """Out-of-sample evaluation: chop the timeline into sequential test folds.

    The strategy parameters are fixed (not fit), so this measures stability of the
    fixed-parameter edge across distinct market regimes rather than tuning. Each fold
    is an unseen, contiguous slice of history.
    """
    idx = None
    for a in cfg.ASSETS:
        idx = data[a].index if idx is None else idx.union(data[a].index)
    idx = idx.sort_values()
    bounds = pd.date_range(idx[0], idx[-1], periods=n_folds + 1)

    rows = []
    for k in range(n_folds):
        start, end = bounds[k], bounds[k + 1]
        bt = EventBacktester(data, cfg)
        curve, rets, mdd = bt.run(start=start, end=end)
        m = metrics_from(curve, rets, mdd, cfg)
        rows.append((f"{start.date()}→{end.date()}", m))
    return rows


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description="Event-driven backtest / walk-forward")
    parser.add_argument("--walk", action="store_true", help="run walk-forward folds")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--synthetic", action="store_true",
                        help="use synthetic data instead of data/*.csv")
    args = parser.parse_args()

    cfg = Config()
    ensure_dir(cfg.OUTPUT_DIR)
    data = None if args.synthetic else load_real_data_if_available()
    if data is None:
        print("Using SYNTHETIC data (no real data/*.csv found or --synthetic set).")
        data = generate_synthetic_ohlcv(cfg.SYNTHETIC_DAYS, cfg.RANDOM_SEED)
    else:
        print("Using REAL data from data/*.csv")

    if args.walk:
        print(f"\n=== WALK-FORWARD ({args.folds} out-of-sample folds) ===")
        rows = walk_forward(data, cfg, args.folds)
        print(f"{'Period':<26}{'CAGR':>9}{'Sharpe':>9}{'MaxDD':>9}{'TotRet':>10}")
        for period, m in rows:
            if "error" in m:
                print(f"{period:<26}  {m['error']}")
                continue
            print(f"{period:<26}{m['CAGR']:>9}{m['Sharpe']:>9}"
                  f"{m['Max Drawdown']:>9}{m['Total Return']:>10}")
        sharpes = [m["_sharpe"] for _, m in rows if "_sharpe" in m]
        if sharpes:
            pos = sum(1 for s in sharpes if s > 0)
            print(f"\nFolds with positive Sharpe: {pos}/{len(sharpes)}  "
                  f"(mean Sharpe {np.mean(sharpes):.2f})")
    else:
        print("\n=== SINGLE FULL-HISTORY PASS ===")
        bt = EventBacktester(data, cfg)
        curve, rets, mdd = bt.run()
        m = metrics_from(curve, rets, mdd, cfg)
        for k, v in m.items():
            if not k.startswith("_"):
                print(f"  {k:16s}: {v}")
        print(f"  {'Trades':16s}: {len(bt.trades)}")
        curve.to_csv(f"{cfg.OUTPUT_DIR}/backtest_equity_real.csv")
        print(f"\nEquity curve saved to {cfg.OUTPUT_DIR}/backtest_equity_real.csv")


if __name__ == "__main__":
    main()
