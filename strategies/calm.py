# Strategy: CALM (Trend-Following with Trailing Stop)
def generate_signal(bar: dict, config: dict) -> dict | None:
    if bar.get("trend_bias") in ("bullish", "bearish") and bar.get("liquidity_confirmed"):
        return {
            "regime": "calm",
            "action": "BUY" if bar["trend_bias"] == "bullish" else "SELL",
            "sl_pips": config["risk_management"]["default_stop_loss_pips"],
            "risk_pct": config["risk_management"]["risk_per_trade_pct"],
            "trailing_stop": True,
        }
    return None
