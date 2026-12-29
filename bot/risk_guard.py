from dataclasses import dataclass

@dataclass
class TradeRequest:
    pair: str
    direction: str
    entry: float
    stop_loss: float
    lot_size: float
    spread_pips: float
    data_is_fresh: bool

class EmergencyBrake:
    def __init__(self, config: dict):
        self.cfg = config
        self.latched_off = False

    def check_order(self, req: TradeRequest, equity: float, peak_equity: float, daily_pnl: float, free_margin_pct: float):
        if self.latched_off:
            return False, "BRAKE_LATCHED_OFF: manual reset required"

        drawdown_pct = ((peak_equity - equity) / peak_equity) * 100 if peak_equity > 0 else 0
        if drawdown_pct >= self.cfg["risk_management"]["max_drawdown_pct"]:
            self.latched_off = True
            return False, f"MAX_DRAWDOWN_HIT: {drawdown_pct:.2f}%"

        daily_loss_pct = (-daily_pnl / equity) * 100 if daily_pnl < 0 and equity > 0 else 0
        if daily_loss_pct >= self.cfg["risk_management"]["max_daily_loss_pct"]:
            return False, f"DAILY_LOSS_LIMIT_HIT: {daily_loss_pct:.2f}%"

        if not req.stop_loss or req.stop_loss <= 0:
            return False, "MISSING_HARD_STOP_LOSS"

        if not req.data_is_fresh:
            return False, "STALE_MARKET_DATA"

        max_spread = self.cfg["broker"]["max_spread_pips"].get(req.pair, 5.0)
        if req.spread_pips > max_spread:
            return False, f"SPREAD_TOO_HIGH: {req.spread_pips} > {max_spread}"

        if free_margin_pct < self.cfg["risk_management"]["min_free_margin_level_pct"]:
            return False, f"LOW_MARGIN_LEVEL: {free_margin_pct:.1f}%"

        return True, "OK"
