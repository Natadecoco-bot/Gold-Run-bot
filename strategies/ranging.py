# Strategy: RANGING (Mean-Reversion at SNR/SD & Volatility Bands)
def generate_signal(bar: dict, config: dict) -> dict | None:
    if bar.get("at_snr_sd_edge") and bar.get("rsi_extreme"):
        return {
            "regime": "ranging",
            "action": "BUY" if bar.get("edge") == "support" else "SELL",
            "sl_pips": config["risk_management"]["default_stop_loss_pips"],
            "risk_pct": config["risk_management"]["risk_per_trade_pct"],
            "trailing_stop": False,
        }
    return None
