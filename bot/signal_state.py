import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple


STATE_FILE = Path("state/last_signal.json")
PIP_SIZE_XAUUSD = 0.10
STOP_LOSS_PIPS = 50.0


def build_fingerprint(signal: Dict) -> str:
    zone_bucket = round(float(signal["entry"]) / 1.0)  # bucket 1.00 USD
    payload = "|".join([
        str(signal.get("pair", "XAUUSD")).upper(),
        str(signal.get("timeframe", "M5")).upper(),
        str(signal.get("order_type", "")).upper(),      # BUY_LIMIT / SELL_LIMIT
        str(signal.get("regime", "")).lower(),          # calm/ranging/nervous/free_fall
        str(signal.get("trigger", "")).lower(),         # trend_flip/scalp/reject/order_block
        str(zone_bucket),
        str(STOP_LOSS_PIPS),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_sl_tp(order_type: str, entry: float, rr: float = 2.0) -> Tuple[float, float]:
    sl_distance = STOP_LOSS_PIPS * PIP_SIZE_XAUUSD  # 5.00 USD
    order_type = order_type.upper()
    if order_type == "BUY_LIMIT":
        sl = round(entry - sl_distance, 2)
        tp = round(entry + sl_distance * rr, 2)
    elif order_type == "SELL_LIMIT":
        sl = round(entry + sl_distance, 2)
        tp = round(entry - sl_distance * rr, 2)
    else:
        raise ValueError(f"Unsupported order_type: {order_type}")
    return sl, tp


def load_state() -> Optional[Dict]:
    if not STATE_FILE.exists():
        return None
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def save_state(state: Dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def evaluate_signal(
    signal: Dict,
    now_ts: int,
    current_price: float,
    news_impact: str = "NONE",  # NONE | MINOR | MAJOR
    cooldown_sec: int = 900,    # 15 menit default
) -> Tuple[str, str]:
    """
    Return: (action, reason)
    action: SEND_NEW | SEND_UPDATE | SKIP
    """
    prev = load_state()
    fp = build_fingerprint(signal)
    signal["fingerprint"] = fp

    # 1. Proteksi news besar / kecil
    if news_impact == "MAJOR":
        if prev and prev.get("status") == "PENDING":
            return "SEND_UPDATE", "CANCELLED_MAJOR_NEWS"
        return "SKIP", "BLOCKED_MAJOR_NEWS"

    if news_impact == "MINOR" and prev and prev.get("status") == "PENDING":
        if prev.get("news_flag") != "MINOR":
            return "SEND_UPDATE", "WARN_MINOR_NEWS"

    if not prev:
        return "SEND_NEW", "INITIAL_SIGNAL"

    prev_status = prev.get("status")
    prev_regime = prev.get("regime")
    prev_dir = prev.get("direction")
    prev_entry = float(prev.get("entry", 0.0))
    prev_ts = int(prev.get("ts", 0))
    elapsed = now_ts - prev_ts

    # 2. Cek invalidasi pending order aktif
    if prev_status == "PENDING":
        if prev.get("order_type") == "BUY_LIMIT" and current_price <= prev_entry:
            return "SEND_UPDATE", "TRIGGERED_BUY_LIMIT"
        if prev.get("order_type") == "SELL_LIMIT" and current_price >= prev_entry:
            return "SEND_UPDATE", "TRIGGERED_SELL_LIMIT"
        if prev_regime != signal.get("regime"):
            return "SEND_UPDATE", f"REGIME_CHANGED_{prev_regime}_TO_{signal.get('regime')}"

    # 3. Perubahan arah tren / pemicu valid
    trend_flipped = prev_dir != signal.get("direction")
    trigger_ok = signal.get("trigger") in {"trend_flip", "scalp", "reject", "order_block"}

    if trend_flipped and trigger_ok:
        return "SEND_NEW", "TREND_DIRECTION_CHANGED"

    # 4. Fingerprint sama & masih dalam cooldown
    if fp == prev.get("fingerprint") and elapsed < cooldown_sec:
        return "SKIP", f"COOLDOWN_ACTIVE_{elapsed}s"

    # 5. Zona/trigger baru yang lolos cooldown
    if trigger_ok and elapsed >= cooldown_sec:
        return "SEND_NEW", "NEW_VALID_SETUP_AFTER_COOLDOWN"

    return "SKIP", "NO_MATERIAL_CHANGE"
