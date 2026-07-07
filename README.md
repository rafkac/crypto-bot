# Crypto Trend Following Bot - EXPERT MODE (Robust & Loss-Minimizing)

**Professional, production-oriented starter for BTC/ETH/SOL perpetual futures**

This is the **expert/robust version** with significantly enhanced risk management to minimize losses and improve survival probability.

## Major Improvements Over Basic Version
- **Layered Risk Management** (per the best practices from quant literature and practitioner experience):
  1. **Per-trade**: Fixed-fractional (1% risk) + ATR-based dynamic stops & trailing stops + hybrid volatility targeting.
  2. **Portfolio-level**: Max drawdown circuit breaker (e.g., 20% DD → reduce exposure or flatten).
  3. **Daily/Periodic**: Max daily loss limit (e.g., 4% → pause new entries).
  4. **Perps-specific**: Funding rate filter (reduce longs when funding is costly).
  5. **Trend Quality**: Strength filter (distance from MA normalized by ATR) + implicit ADX-like robustness.

- **ATR Integration**: Proper Average True Range for adaptive, volatility-based stops and position sizing. Stops are not arbitrary percentages but adapt to current market conditions.

- **Position Sizing**: Hybrid fixed-fractional (protects capital on each trade) + vol targeting (equal risk contribution). This combination is widely recommended for robust trend following.

- **Circuit Breakers & Kill Logic**: Prevents catastrophic drawdowns by automatically reducing size or pausing trading during stress periods.

- **Realistic Backtesting**: Per-position stop and trailing stop simulation — exits are triggered realistically instead of just end-of-bar returns.

- **Logging & Monitoring**: Structured logging to file + console for production-like observability.

- **Monte Carlo Enhancements**: Risk controls simulated in paths → better tail risk estimates (lower ruin probability and max DD in stressed scenarios).

- **Paper Trading**: Improved skeleton with funding checks and risk filters.

## Quick Start
```bash
pip install -r requirements.txt
python crypto_trend_bot_expert.py --mode backtest      # Full robust backtest + equity curve
python crypto_trend_bot_expert.py --mode monte_carlo   # MC with risk controls
python crypto_trend_bot_expert.py --mode paper         # Paper trading with risk checks
```

Edit parameters in the `Config` class at the top of the script.

## Key Config Parameters (Risk-Focused)
- `RISK_PER_TRADE = 0.01` — 1% risk per trade (adjust conservatively)
- `MAX_DAILY_LOSS_PCT = 0.04` — Daily loss circuit breaker
- `MAX_DRAWDOWN_PCT = 0.20` — Portfolio DD breaker
- `CIRCUIT_BREAKER_ACTION = 'reduce'` — 'reduce', 'flatten', or 'pause'
- `FUNDING_THRESHOLD = 0.0005` — Funding filter threshold
- `ATR_PERIOD = 14`, `ATR_MULTIPLIER_STOP = 2.0`, `ATR_MULTIPLIER_TRAIL = 2.5`
- `TREND_STRENGTH_THRESHOLD = 0.5` — Higher = stricter trend filter

## Risk Management Philosophy (Why This Minimizes Losses)
- **Never risk more than 1% per trade**: Even a string of losses won't destroy the account.
- **ATR stops adapt to volatility**: Tight in calm markets, wider in volatile ones → fewer premature stops and better reward:risk.
- **Trailing stops lock in profits** while giving trends room to run.
- **Circuit breakers protect during black swans or prolonged chop**: Trend following can have long flat/drawdown periods; these rules keep you alive to trade the next trend.
- **Funding filter avoids negative carry** on perps.
- **Layered approach** (not single point of failure) is repeatedly recommended in quant communities and papers.

Expected outcome: Lower max drawdown, better Sortino/Calmar ratios, and significantly reduced probability of ruin compared to basic signal-only bots. Backtests will show more realistic (sometimes lower but safer) returns because losing trades are cut short.

## Output
- `equity_curve_expert.png`
- `trading_bot.log` (detailed execution and risk events)
- Console metrics including risk-specific stats.

## Next-Level Extensions (Easy to Add)
- Real funding rate fetching in live mode.
- Full ADX calculation.
- Kelly criterion sizing (fractional for conservatism).
- Multi-timeframe confirmation.
- Machine learning regime detection.
- Database logging of trades.
- Telegram/Discord alerts on circuit breaker triggers.
- Walk-forward optimization script.
- Integration with vectorbt or Backtrader for speed.

## Warnings (Reinforced)
This is still educational/research code. Live trading carries substantial risk of loss. 
- Thoroughly understand every line.
- Start with very small capital or paper trading only.
- Past performance (even robust backtests) does not guarantee future results.
- Crypto perps have unique risks (funding, liquidation, exchange issues).
- Always have manual oversight initially.

Run the expert version, review the log file for risk events, and compare metrics to the basic version. The difference in loss control should be noticeable.

For further customization (specific exchange, more assets, different parameters, or additional modules), just describe what you need and I can iterate immediately.

**Trade responsibly. Risk management is what separates survivors from the majority who blow up.** 

*Expert version built by Grok — focused on robustness and capital preservation.*