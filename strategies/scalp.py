def generate_signal(bar: dict, config: dict) -> dict | None:
    """
    Profil scalping XAUUSD (M5): lebih sensitif pada pullback & rejection,
    tetap menahan sinyal jika data tidak fresh atau spread terlalu lebar.
    """
    if not bar.get("data_is_fresh", True):
        return None

    max_spread = (
        config.get("broker", {})
        .get("max_spread_pips", {})
        .get("XAUUSD", 3.5)
    )
    spread = float(bar.get("spread_pips", 0.0))
    if spread > max_spread:
        return None

    bias = str(bar.get("trend_bias", "")).lower()
    has_edge = bool(bar.get("at_snr_sd_edge")) or bool(bar.get("order_block_confirmed"))
    liq_ok = bool(bar.get("liquidity_confirmed", True))

    if not (has_edge and liq_ok):
        return None

    risk_cfg = config.get("risk_management", {})
    sl_pips = float(risk_cfg.get("default_stop_loss_pips", 50))
    risk_pct = float(risk_cfg.get("risk_per_trade_pct", 0.5))

    if bias == "bullish":
        return {
            "action": "BUY_LIMIT",
            "sl_pips": sl_pips,
            "risk_pct": risk_pct,
            "trailing_stop": True,
            "mode": "scalp",
        }

    if bias == "bearish":
        return {
            "action": "SELL_LIMIT",
            "sl_pips": sl_pips,
            "risk_pct": risk_pct,
            "trailing_stop": True,
            "mode": "scalp",
        }

    return None
