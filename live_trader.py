#!/usr/bin/env python3
"""
Live (and testnet) execution engine for the Crypto Trend Bot.

This module connects the REAL strategy (dual-EMA + ATR, from crypto_trend_bot_expert)
to Binance USDⓈ-M Futures via ccxt. It fetches live OHLCV, computes the same signals
used in the backtest, sizes positions with the existing RiskManager, and places
real market entries with attached stop-loss (STOP_MARKET, reduceOnly) orders.

SAFETY:
- Defaults to TESTNET (set_sandbox_mode). You must explicitly pass live=True AND
  set BINANCE_LIVE_CONFIRM=I_UNDERSTAND_THE_RISK to trade real money.
- dry_run=True logs intended orders without sending them.

Educational / research use only. Live trading carries a high risk of loss.
"""

import os
import time
import logging

import numpy as np
import pandas as pd
import ccxt

from crypto_trend_bot_expert import (
    Config,
    RiskManager,
    compute_ema,
    calculate_atr,
)

logger = logging.getLogger(__name__)


class LiveTrader:
    def __init__(self, config=None, live=False, dry_run=True, poll_seconds=3600):
        """
        live=False  -> Binance Futures TESTNET (paper money on real infra)
        live=True   -> REAL money (requires BINANCE_LIVE_CONFIRM env guard)
        dry_run=True -> compute & log orders but do NOT send them
        poll_seconds -> how often to re-evaluate signals (3600 = 1h; bot uses 1d candles)
        """
        self.cfg = config or Config()
        self.risk_manager = RiskManager(self.cfg)
        self.dry_run = dry_run
        self.live = live
        self.poll_seconds = poll_seconds

        api_key = os.environ.get("BINANCE_API_KEY")
        api_secret = os.environ.get("BINANCE_API_SECRET")
        if not api_key or not api_secret:
            raise RuntimeError(
                "Set BINANCE_API_KEY and BINANCE_API_SECRET environment variables "
                "(use testnet keys from https://testnet.binancefuture.com unless going live)."
            )

        if live:
            confirm = os.environ.get("BINANCE_LIVE_CONFIRM")
            if confirm != "I_UNDERSTAND_THE_RISK":
                raise RuntimeError(
                    "Refusing to start LIVE real-money trading. To proceed, set "
                    "BINANCE_LIVE_CONFIRM=I_UNDERSTAND_THE_RISK in your environment."
                )

        self.exchange = ccxt.binance({
            "apiKey": api_key,
            "secret": api_secret,
            "enableRateLimit": True,
            "options": {
                "defaultType": "future",  # USDⓈ-M futures
                # Demo host is futures-only: only load linear markets so ccxt never
                # calls the spot/margin (sapi) endpoints, which don't exist there.
                "fetchMarkets": {"types": ["linear"]},
            },
            # The demo/futures host has no spot 'sapi' endpoints, so disable the
            # currency fetch that load_markets() would otherwise trigger.
            "has": {"fetchCurrencies": False},
        })

        if not live:
            # Binance deprecated set_sandbox_mode for futures; point the API URLs at the
            # demo/testnet futures host (testnet.binancefuture.com) directly instead.
            # Keys must be created at the Binance Demo Trading API management page.
            self.exchange.urls["api"] = self.exchange.urls["test"]
            logger.info("LiveTrader connected to Binance Futures DEMO trading (testnet host).")
        else:
            logger.warning("LiveTrader connected to Binance Futures LIVE (REAL MONEY).")

        # Load markets up front so symbol/precision lookups work.
        self.exchange.load_markets()

    # ------------------------------------------------------------------ data
    def fetch_ohlcv_df(self, asset, limit=None):
        """Fetch recent OHLCV and return a DataFrame matching backtest column layout."""
        limit = limit or (self.cfg.EMA_SLOW + self.cfg.ATR_PERIOD + 50)
        raw = self.exchange.fetch_ohlcv(asset, timeframe=self.cfg.TIMEFRAME, limit=limit)
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms")
        df = df.set_index("ts")
        return df

    def compute_live_signal(self, df):
        """Same dual-EMA + trend-strength logic as the backtest, on the latest closed bar.

        Returns (direction in {-1,0,1}, latest_atr, latest_close).
        """
        close = df["close"]
        ema_fast = compute_ema(close, self.cfg.EMA_FAST)
        ema_slow = compute_ema(close, self.cfg.EMA_SLOW)
        atr = calculate_atr(df, self.cfg.ATR_PERIOD)

        long_cond = (close > ema_slow) & (ema_fast > ema_slow)
        short_cond = (close < ema_slow) & (ema_fast < ema_slow)

        strength = (close - ema_slow).abs() / atr.replace(0, np.nan)
        strong = strength > self.cfg.TREND_STRENGTH_THRESHOLD

        sig = pd.Series(0, index=close.index)
        sig[long_cond & strong] = 1
        sig[short_cond & strong] = -1

        # Use the last fully-closed bar (index -2) to avoid acting on a forming candle.
        i = -2 if len(sig) >= 2 else -1
        return int(sig.iloc[i]), float(atr.iloc[i]), float(close.iloc[i])

    # --------------------------------------------------------------- account
    def get_equity_usdt(self):
        bal = self.exchange.fetch_balance()
        return float(bal["total"].get("USDT", 0.0))

    def get_open_position(self, asset):
        """Return signed contract amount for the asset (positive long, negative short, 0 flat)."""
        try:
            positions = self.exchange.fetch_positions([asset])
        except Exception as e:
            logger.error(f"fetch_positions failed for {asset}: {e}")
            return 0.0
        for p in positions:
            contracts = float(p.get("contracts") or 0)
            if contracts == 0:
                continue
            side = p.get("side")
            return contracts if side == "long" else -contracts
        return 0.0

    # ----------------------------------------------------------------- order
    def place_entry_with_stop(self, asset, direction, notional, price, atr):
        """Place a market entry sized by notional, then a reduceOnly stop-market."""
        amount = notional / price if price > 0 else 0
        amount = float(self.exchange.amount_to_precision(asset, amount))
        if amount <= 0:
            logger.info(f"{asset}: computed amount {amount} <= 0, skipping.")
            return

        side = "buy" if direction > 0 else "sell"
        stop_dist = atr * self.cfg.ATR_MULTIPLIER_STOP
        stop_price = price - stop_dist if direction > 0 else price + stop_dist
        stop_price = float(self.exchange.price_to_precision(asset, stop_price))

        if self.dry_run:
            logger.info(
                f"[DRY_RUN] {asset}: {side} {amount} @~{price} "
                f"(notional ${notional:,.0f}) + STOP_MARKET {stop_price}"
            )
            return

        # Market entry
        entry = self.exchange.create_order(asset, "market", side, amount)
        logger.info(f"{asset}: ENTRY {side} {amount} -> order {entry.get('id')}")

        # Attached protective stop (reduceOnly, opposite side)
        stop_side = "sell" if direction > 0 else "buy"
        self.exchange.create_order(
            asset, "STOP_MARKET", stop_side, amount, None,
            {"stopPrice": stop_price, "reduceOnly": True},
        )
        logger.info(f"{asset}: STOP_MARKET {stop_side} {amount} @ {stop_price} (reduceOnly)")

    def flatten(self, asset, signed_amount):
        """Close an existing position with a reduceOnly market order."""
        amount = abs(signed_amount)
        side = "sell" if signed_amount > 0 else "buy"
        if self.dry_run:
            logger.info(f"[DRY_RUN] {asset}: flatten {side} {amount} (reduceOnly)")
            return
        self.exchange.create_order(
            asset, "market", side, amount, None, {"reduceOnly": True}
        )
        logger.info(f"{asset}: FLATTEN {side} {amount}")

    # ------------------------------------------------------------------ loop
    def step(self):
        """One evaluation pass across all configured assets."""
        equity = self.get_equity_usdt()
        if equity <= 0:
            logger.warning("Account USDT equity is 0 — fund the (testnet) account first.")
            return

        for asset in self.cfg.ASSETS:
            try:
                df = self.fetch_ohlcv_df(asset)
                direction, atr, price = self.compute_live_signal(df)
                current = self.get_open_position(asset)

                logger.info(
                    f"{asset}: signal={direction} price={price:.2f} atr={atr:.2f} "
                    f"position={current}"
                )

                # Exit if we hold a position whose direction no longer matches the signal.
                if current != 0 and np.sign(current) != direction:
                    self.flatten(asset, current)
                    current = 0.0

                if direction == 0 or current != 0:
                    continue  # flat-signal, or already in the right direction

                # Funding filter (real rate from exchange).
                funding_mult = 1.0
                try:
                    fr = self.exchange.fetch_funding_rate(asset)
                    funding_mult = self.risk_manager.apply_funding_filter(
                        fr.get("fundingRate", 0) or 0, direction
                    )
                except Exception as e:
                    logger.debug(f"funding fetch failed for {asset}: {e}")

                notional = self.risk_manager.calculate_position_size(
                    equity, price, atr, direction
                ) * funding_mult

                if notional and abs(notional) > 0:
                    self.place_entry_with_stop(asset, direction, abs(notional), price, atr)

            except Exception as e:
                logger.error(f"Error processing {asset}: {e}")

    def run(self, iterations=None):
        logger.info(
            f"Starting LiveTrader loop (live={self.live}, dry_run={self.dry_run}, "
            f"poll={self.poll_seconds}s)"
        )
        i = 0
        try:
            while iterations is None or i < iterations:
                logger.info(f"--- Pass {i + 1} ---")
                self.step()
                i += 1
                if iterations is not None and i >= iterations:
                    break
                time.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            logger.info("LiveTrader stopped by user.")
