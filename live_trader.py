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
import json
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

        # Persisted stop levels: {asset: {"stop": price, "direction": ±1}}.
        # This is the source of truth for the synthetic-stop safety net, and it
        # survives restarts so a position is never left unmonitored after a crash.
        env = "live" if live else "demo"
        self.stops_path = os.path.join(self.cfg.OUTPUT_DIR, f"stops_{env}.json")
        self.stops = self._load_stops()

    # ------------------------------------------------------------ stop state
    def _load_stops(self):
        if os.path.exists(self.stops_path):
            try:
                with open(self.stops_path) as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Could not read stops file {self.stops_path}: {e}")
        return {}

    def _save_stops(self):
        os.makedirs(os.path.dirname(self.stops_path), exist_ok=True)
        with open(self.stops_path, "w") as f:
            json.dump(self.stops, f, indent=2)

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
        """Compute the signal using the EXACT same function as the backtest.

        Reusing backtest_engine.compute_signal_frame (which includes the ADX regime
        filter) guarantees the live bot trades the same strategy that was validated
        out-of-sample — no drift between backtest and live.

        Returns (direction in {-1,0,1}, latest_atr, latest_close).
        """
        # Imported here to avoid a circular import at module load.
        from backtest_engine import compute_signal_frame

        sig, atr = compute_signal_frame(df, self.cfg)
        close = df["close"]
        # ccxt returns the still-forming current candle as the last row (-1); the last
        # FULLY CLOSED bar is -2. ATR/close are read from that closed bar. The signal is
        # already shifted +1 inside compute_signal_frame, so the entry decision derived
        # from the last closed bar lives at sig index -1.
        if len(close) >= 2:
            return int(sig.iloc[-1]), float(atr.iloc[-2]), float(close.iloc[-2])
        return int(sig.iloc[-1]), float(atr.iloc[-1]), float(close.iloc[-1])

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

        # Always record the stop level locally first. This is the synthetic-stop
        # safety net and the source of truth — it protects the position even if the
        # native exchange stop below fails to rest (e.g. Binance demo silently
        # drops trigger orders). Persisted so it survives a restart.
        self.stops[asset] = {
            "stop": stop_price,
            "direction": int(direction),
            "entry": float(price),
        }
        self._save_stops()

        # Try to also place a native server-side stop (works on live; protects
        # even if the bot is offline). Then VERIFY it actually rests — never trust
        # the create_order response alone.
        stop_side = "sell" if direction > 0 else "buy"
        native_ok = False
        try:
            self.exchange.create_order(
                asset, "STOP_MARKET", stop_side, amount, None,
                {"stopPrice": stop_price, "triggerPrice": stop_price, "reduceOnly": True},
            )
            native_ok = self._native_stop_rests(asset, stop_price)
        except Exception as e:
            logger.error(f"{asset}: native stop placement failed: {e}")

        if native_ok:
            logger.info(
                f"{asset}: STOP_MARKET {stop_side} {amount} @ {stop_price} "
                f"(reduceOnly) — verified resting on exchange."
            )
        else:
            logger.warning(
                f"{asset}: native stop did NOT rest on the exchange. Position is "
                f"protected by the bot's SYNTHETIC stop @ {stop_price} only — this "
                f"requires the bot to keep running. (Expected on Binance demo.)"
            )

    def _native_stop_rests(self, asset, stop_price):
        """Confirm a reduceOnly stop order is actually open on the exchange."""
        try:
            for o in self.exchange.fetch_open_orders(asset):
                trig = o.get("triggerPrice") or o.get("stopPrice")
                otype = (o.get("type") or "").lower()
                if trig and "stop" in otype and o.get("status") == "open":
                    return True
        except Exception as e:
            logger.error(f"{asset}: could not verify native stop: {e}")
        return False

    def flatten(self, asset, signed_amount, reason=""):
        """Close an existing position with a reduceOnly market order."""
        amount = abs(signed_amount)
        side = "sell" if signed_amount > 0 else "buy"
        tag = f" ({reason})" if reason else ""
        if self.dry_run:
            logger.info(f"[DRY_RUN] {asset}: flatten {side} {amount} (reduceOnly){tag}")
            return
        self.exchange.create_order(
            asset, "market", side, amount, None, {"reduceOnly": True}
        )
        logger.info(f"{asset}: FLATTEN {side} {amount}{tag}")
        # Cancel any leftover native stop and clear the recorded stop level.
        try:
            self.exchange.cancel_all_orders(asset)
        except Exception:
            pass
        if asset in self.stops:
            del self.stops[asset]
            self._save_stops()

    def update_trailing_stop(self, asset, live_price, atr, current):
        """Ratchet the recorded stop in the favorable direction to lock in profit.

        Uses the same ATR-based trailing logic as the backtest's RiskManager. The
        stop only ever moves up (for longs) or down (for shorts); it never loosens.
        Re-syncs the native exchange stop too when one is in use.
        """
        rec = self.stops.get(asset)
        if not rec or current == 0 or atr <= 0:
            return
        direction = rec.get("direction", int(np.sign(current)))
        entry = rec.get("entry", live_price)
        new_stop = self.risk_manager.update_trailing_stop(
            entry, live_price, atr, direction, rec["stop"]
        )
        new_stop = float(self.exchange.price_to_precision(asset, new_stop))
        if new_stop != rec["stop"]:
            logger.info(
                f"{asset}: trailing stop {rec['stop']} -> {new_stop} "
                f"(price {live_price:.2f})"
            )
            rec["stop"] = new_stop
            self._save_stops()
            self._resync_native_stop(asset, abs(current), direction, new_stop)

    def _resync_native_stop(self, asset, amount, direction, stop_price):
        """Cancel and re-place the native stop at the new level (live accounts)."""
        if self.dry_run:
            return
        stop_side = "sell" if direction > 0 else "buy"
        try:
            self.exchange.cancel_all_orders(asset)
            self.exchange.create_order(
                asset, "STOP_MARKET", stop_side, amount, None,
                {"stopPrice": stop_price, "triggerPrice": stop_price, "reduceOnly": True},
            )
        except Exception as e:
            logger.debug(f"{asset}: native stop resync skipped: {e}")

    def check_synthetic_stop(self, asset, price, current):
        """Exit via market order if price has crossed the recorded stop level.

        This is the safety net that works on demo AND live, and the only stop that
        functions when the native exchange stop failed to rest. Returns True if it
        closed the position.
        """
        rec = self.stops.get(asset)
        if not rec or current == 0:
            return False
        stop = rec["stop"]
        breached = (current > 0 and price <= stop) or (current < 0 and price >= stop)
        if breached:
            logger.warning(
                f"{asset}: SYNTHETIC STOP hit (price {price:.2f} crossed stop {stop:.2f}) "
                f"— closing position."
            )
            self.flatten(asset, current, reason="synthetic stop")
            return True
        return False

    # ------------------------------------------------------------------ loop
    def step(self):
        """One evaluation pass across all configured assets."""
        try:
            equity = self.get_equity_usdt()
        except Exception as e:
            logger.error(f"Could not fetch equity this pass (will retry next pass): {e}")
            return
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

                # 1) Manage the open position FIRST, against the LIVE price (not the
                #    last closed daily bar): ratchet the trailing stop to lock in
                #    profit, then exit if price has crossed the (possibly trailed) stop.
                if current != 0:
                    try:
                        live_price = float(self.exchange.fetch_ticker(asset)["last"])
                    except Exception:
                        live_price = price  # fall back to bar close
                    self.update_trailing_stop(asset, live_price, atr, current)
                    if self.check_synthetic_stop(asset, live_price, current):
                        current = 0.0
                        continue

                # 2) Exit if we hold a position whose direction no longer matches the signal.
                if current != 0 and np.sign(current) != direction:
                    self.flatten(asset, current, reason="signal flip")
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
                try:
                    self.step()
                except Exception as e:
                    # A transient error (network blip, exchange 5xx, rate limit) must
                    # never kill the loop — log it and carry on to the next pass.
                    logger.error(f"Pass {i + 1} failed, continuing to next pass: {e}")
                i += 1
                if iterations is not None and i >= iterations:
                    break
                time.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            logger.info("LiveTrader stopped by user.")
