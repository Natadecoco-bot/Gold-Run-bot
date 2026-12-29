# Strategy: NERVOUS (Half Risk Size + Wider ATR Stop)
def generate_signal(bar: dict, config: dict) -> dict | None:
    if bar.get("order_block_confirmed") and bar.get("liquidity_confirmed"):
        return {
            "regime": "nervous",
            "action": "BUY" if bar["trend_bias"] == "bullish" else "SELL",
            "sl_pips": int(config["risk_management"]["default_stop_loss_pips"] * 1.5),
            "risk_pct": config["risk_management"]["risk_per_trade_pct"] * 0.5,
            "trailing_stop": True,
        }
    return None
