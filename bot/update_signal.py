import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib import parse, request

# Pastikan root folder aurum_forex_fund / Gold-Run-bot ada di sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bot.market_data import fetch_xauusd_snapshot
from bot.regime_detector import RegimeDetector
from bot.risk_guard import EmergencyBrake, TradeRequest
from bot.signal_state import (
    STOP_LOSS_PIPS,
    compute_sl_tp,
    evaluate_signal,
    load_state,
    save_state,
)
from strategies import calm, free_fall, nervous, ranging

STRATEGY_MAP = {
    "calm": calm,
    "ranging": ranging,
    "nervous": nervous,
    "free_fall": free_fall,
}

DEFAULT_CONFIG = {
    "broker": {"max_spread_pips": {"XAUUSD": 3.5, "BTCUSD": 25.0}},
    "risk_management": {
        "account_equity_usd": 1000.0,
        "risk_per_trade_pct": 1.0,
        "max_daily_loss_pct": 3.0,
        "max_drawdown_pct": 15.0,
        "default_stop_loss_pips": 50,
        "min_free_margin_level_pct": 200.0,
    },
}


def load_config() -> dict:
    """Load config from JSON/YAML if PyYAML is available, otherwise fallback to defaults."""
    cfg_path = ROOT_DIR / "config" / "forex_fund.yaml"
    if cfg_path.exists():
        try:
            import yaml  # type: ignore

            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return DEFAULT_CONFIG


def load_agent_config() -> dict | None:
    """Baca m5_9agent_config.json jika tersedia di ROOT_DIR atau folder skrip."""
    candidates = [
        ROOT_DIR / "m5_9agent_config.json",
        Path(__file__).resolve().parent / "m5_9agent_config.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
            except Exception as exc:
                print(f"[WARN] Gagal baca {path.name}: {exc}")
    return None


def verify_agent_config_preflight(strict: bool = False) -> Path | None:
    """
    Pre-flight check sebelum run: pastikan m5_9agent_config.json ada dan JSON-nya valid.
    Set STRICT_AGENT_CONFIG=true (atau strict=True) untuk menghentikan skrip jika hilang/rusak.
    """
    candidates = [
        ROOT_DIR / "m5_9agent_config.json",
        Path(__file__).resolve().parent / "m5_9agent_config.json",
    ]
    found = next((p for p in candidates if p.exists()), None)
    if found is None:
        msg = f"[ERR] m5_9agent_config.json tidak ditemukan di: {[str(p) for p in candidates]}"
        if strict:
            raise FileNotFoundError(msg)
        print(msg.replace("[ERR]", "[WARN]"))
        return None

    try:
        with open(found, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Root JSON harus berupa object/dict")
        print(f"[OK] Pre-flight config valid: {found} (mode={data.get('mode', 'paper')})")
        return found
    except Exception as exc:
        msg = f"[ERR] m5_9agent_config.json tidak valid ({found}): {exc}"
        if strict:
            raise ValueError(msg) from exc
        print(msg.replace("[ERR]", "[WARN]"))
        return None


def _parse_hhmm_minutes(val: str) -> int:
    parts = val.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def check_9agent_guards(
    agent_cfg: dict | None,
    pair: str,
    timeframe: str,
    regime: str,
    news_impact: str,
    bar: dict,
    candidate: dict | None,
    equity: float,
    daily_pnl: float,
    consecutive_losses: int,
    now_ts: int,
) -> tuple[bool, str, dict]:
    """
    Evaluasi aturan dari m5_9agent_config.json (Feed, Session, News, HTF, Shield, Kill-Switch).
    Mengembalikan (ok, reason, meta_audit).
    """
    meta = {
        "agent_config_loaded": bool(agent_cfg),
        "mode": agent_cfg.get("mode", "paper") if agent_cfg else "legacy",
        "blocked_by": None,
        "warnings": [],
    }
    if not agent_cfg:
        return True, "NO_AGENT_CONFIG", meta

    agents = agent_cfg.get("agents", {})
    ks = agent_cfg.get("kill_switch", {})

    # 1. Feed / Stale Guard
    feed_cfg = agents.get("1_feed_ingestion", {})
    max_age = float(ks.get("stale_feed_max_age_sec", feed_cfg.get("max_price_age_sec", 30)))
    price_age_sec = float(bar.get("price_age_sec", 0.0))
    if not bar.get("data_is_fresh", True):
        if ks.get("halt_on_stale_feed", True) or feed_cfg.get("fallback_on_error") == "HALT_STALE_FEED":
            meta["blocked_by"] = "1_feed_ingestion"
            return False, "STALE_FEED", meta
        meta["warnings"].append("STALE_FEED_WARN")
    if price_age_sec > max_age:
        meta["blocked_by"] = "1_feed_ingestion"
        return False, f"STALE_FEED_{price_age_sec:.0f}s", meta

    # 2. Session / Regime Guard
    sess_cfg = agents.get("2_regime_session", {})
    if sess_cfg.get("enabled", False) and sess_cfg.get("block_dead_hours", False):
        pair_key = "BTC" if pair.startswith("BTC") else pair
        sessions = sess_cfg.get("active_sessions_utc", {}).get(pair_key)
        if sessions:
            now_utc = datetime.fromtimestamp(now_ts, tz=timezone.utc)
            cur_min = now_utc.hour * 60 + now_utc.minute
            in_session = False
            for s in sessions:
                start_m = _parse_hhmm_minutes(s.get("start", "00:00"))
                end_m = _parse_hhmm_minutes(s.get("end", "23:59"))
                if start_m <= cur_min <= end_m:
                    in_session = True
                    break
            if not in_session:
                meta["blocked_by"] = "2_regime_session"
                return False, f"OUT_OF_SESSION_UTC_{pair_key}", meta

    # 3. News Guard
    news_cfg = agents.get("3_news_event_guard", {})
    if news_cfg.get("enabled", False) and news_cfg.get("block_high_impact_only", True):
        if news_impact in {"HIGH", "MAJOR"}:
            meta["blocked_by"] = "3_news_event_guard"
            return False, f"NEWS_BLACKOUT_{news_impact}", meta

    # 5. HTF Alignment Guard (cek ringan dari trend_bias jika tersedia)
    htf_cfg = agents.get("5_htf_alignment", {})
    if htf_cfg.get("enabled", False) and htf_cfg.get("reject_counter_trend", False) and candidate:
        bias = str(bar.get("trend_bias", "")).lower()
        direction = str(candidate.get("direction", "")).upper()
        if (direction == "BUY" and bias == "bearish") or (direction == "SELL" and bias == "bullish"):
            meta["blocked_by"] = "5_htf_alignment"
            return False, f"HTF_COUNTER_TREND_{bias}", meta

    # 7. Shield & Kill-Switch
    shield_cfg = agents.get("7_shield_risk", {})
    if ks.get("enabled", False):
        max_loss_pct = float(ks.get("max_daily_loss_pct", 3.0))
        if equity > 0 and daily_pnl < 0:
            loss_pct = (abs(daily_pnl) / equity) * 100.0
            if loss_pct >= max_loss_pct:
                meta["blocked_by"] = "kill_switch"
                return False, f"DAILY_LOSS_{loss_pct:.2f}pct", meta

        max_streak = int(ks.get("max_consecutive_losses", 3))
        if consecutive_losses >= max_streak:
            meta["blocked_by"] = "kill_switch"
            return False, f"LOSS_STREAK_{consecutive_losses}", meta

    if shield_cfg.get("enabled", False):
        spread_map = shield_cfg.get("max_spread_pips", {})
        pair_key = "BTC" if pair.startswith("BTC") else pair
        max_spread = spread_map.get(pair, spread_map.get(pair_key))
        if max_spread is not None and float(bar.get("spread_pips", 0.0)) > float(max_spread):
            meta["blocked_by"] = "7_shield_risk"
            return False, f"SPREAD_{bar.get('spread_pips')}_GT_{max_spread}", meta

        if candidate is not None:
            sl_pips = float(candidate.get("sl_pips", STOP_LOSS_PIPS))
            min_sl = float(shield_cfg.get("min_sl_pips", 15))
            max_sl = float(shield_cfg.get("max_sl_pips", 80))
            if sl_pips < min_sl or sl_pips > max_sl:
                meta["blocked_by"] = "7_shield_risk"
                return False, f"SL_OUT_OF_RANGE_{sl_pips}", meta

    return True, "APPROVE", meta


def append_journal_log(agent_cfg: dict | None, entry: dict) -> None:
    """9_journal_auditor: catat sinyal lolos/diblokir ke state/agent_journal.jsonl."""
    journal_cfg = (agent_cfg or {}).get("agents", {}).get("9_journal_auditor", {})
    if agent_cfg and not journal_cfg.get("enabled", True):
        return
    if entry.get("status") == "BLOCKED" and not journal_cfg.get("log_blocked_signals", True):
        return
    if entry.get("status") == "APPROVED" and not journal_cfg.get("log_approved_signals", True):
        return

    log_dir = ROOT_DIR / "state"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "agent_journal.jsonl"
    try:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[WARN] Gagal tulis agent_journal.jsonl: {exc}")


def send_telegram_alert(text: str, chat_ids: list[str], token: str) -> None:
    if not token or not chat_ids:
        print("[WARN] TELEGRAM_BOT_TOKEN atau TELEGRAM_CHAT_IDS belum di-set. Skip kirim.")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chat_id in chat_ids:
        payload = parse.urlencode({
            "chat_id": chat_id.strip(),
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }).encode("utf-8")
        req = request.Request(url, data=payload, method="POST")
        try:
            with request.urlopen(req, timeout=15) as resp:
                resp.read()
            print(f"[OK] Sent Telegram alert to {chat_id.strip()}")
        except Exception as exc:
            print(f"[ERR] Failed to send Telegram alert to {chat_id.strip()}: {exc}")


def send_telegram_photo(photo_path: Path, caption: str, chat_ids: list[str], token: str) -> bool:
    if not token or not chat_ids or not photo_path.exists():
        print("[WARN] Token, chat_ids, atau file chart tidak tersedia. Skip kirim foto.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    photo_bytes = photo_path.read_bytes()
    sent_any = False

    for chat_id in chat_ids:
        boundary = f"----GoldRunBoundary{uuid.uuid4().hex}"
        parts = []

        def add_field(name: str, value: str) -> None:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n".encode("utf-8")
            )

        add_field("chat_id", chat_id.strip())
        add_field("caption", caption[:1024])
        add_field("parse_mode", "HTML")

        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="photo"; filename="{photo_path.name}"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("utf-8")
        body = b"".join(parts) + header + photo_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=25) as resp:
                resp.read()
            print(f"[OK] Sent Telegram chart to {chat_id.strip()}")
            sent_any = True
        except Exception as exc:
            print(f"[ERR] Failed to send Telegram chart to {chat_id.strip()}: {exc}")

    return sent_any


def derive_bar_from_candles(candles: list[dict], pair: str, fallback_bar: dict) -> dict:
    """Hitung ATR/avg_atr/trend_strength sederhana dari OHLC jika tersedia."""
    if not candles or len(candles) < 10:
        return fallback_bar

    pip_size = 0.10 if pair.upper() == "XAUUSD" else 0.01
    ranges = []
    for c in candles[-20:]:
        tr = max(
            float(c["high"]) - float(c["low"]),
            abs(float(c["high"]) - float(c["close"])),
            abs(float(c["low"]) - float(c["close"])),
        )
        ranges.append(tr / pip_size)

    atr_pips = sum(ranges[-5:]) / max(1, len(ranges[-5:]))
    avg_atr_pips = sum(ranges) / max(1, len(ranges))
    first_close = float(candles[-10]["close"])
    last_close = float(candles[-1]["close"])
    trend_strength = min(1.0, abs(last_close - first_close) / max(0.5, avg_atr_pips * pip_size * 3.0))
    trend_bias = "bullish" if last_close >= first_close else "bearish"

    last_candle = candles[-1]
    body = abs(float(last_candle["close"]) - float(last_candle["open"]))
    upper_wick = float(last_candle["high"]) - max(float(last_candle["open"]), float(last_candle["close"]))
    lower_wick = min(float(last_candle["open"]), float(last_candle["close"])) - float(last_candle["low"])
    has_reject = (upper_wick > body * 1.5) or (lower_wick > body * 1.5)

    bar = dict(fallback_bar)
    bar["atr"] = round(atr_pips * 0.1, 3)
    bar["avg_atr"] = round(avg_atr_pips * 0.1, 3)
    bar["trend_strength"] = round(trend_strength, 3)
    bar["trend_bias"] = trend_bias
    bar["at_snr_sd_edge"] = has_reject or bar["at_snr_sd_edge"]
    return bar


def compute_scalp_sl_tp(order_type: str, entry: float, sl_pips: float, rr: float) -> tuple[float, float]:
    """Hitung SL/TP rapat untuk scalping XAUUSD (1 pip = 0.10)."""
    pip_size = 0.10
    sl_dist = sl_pips * pip_size
    tp_dist = sl_dist * rr
    if order_type == "BUY_LIMIT":
        return round(entry - sl_dist, 2), round(entry + tp_dist, 2)
    return round(entry + sl_dist, 2), round(entry - tp_dist, 2)


def build_limit_candidate(
    pair: str,
    timeframe: str,
    regime: str,
    signal: dict | None,
    bar: dict,
    current_price: float,
    trade_mode: str = "normal",
) -> dict | None:
    if signal is None:
        return None

    is_scalp = trade_mode == "scalp" or signal.get("mode") == "scalp"
    pullback_offset = float(os.getenv("SCALP_OFFSET", "0.4")) if is_scalp else 1.5
    rr = float(os.getenv("SCALP_RR", "1.0")) if is_scalp else 2.0
    sl_pips = float(os.getenv("SCALP_SL_PIPS", "25")) if is_scalp else float(STOP_LOSS_PIPS)

    action = str(signal.get("action", "")).upper()
    if "BUY" in action:
        direction = "BUY"
        order_type = "BUY_LIMIT"
        entry = round(current_price - pullback_offset, 2)
        trigger = "scalp_pullback" if is_scalp else (
            "order_block" if bar.get("order_block_confirmed") else ("reject" if bar.get("at_snr_sd_edge") else "scalp")
        )
        reason = (
            f"Scalp pullback ke zona BUY LIMIT (-{pullback_offset:.2f})"
            if is_scalp
            else "Pullback ke zona BUY LIMIT (OB/support aktif)"
        )
    elif "SELL" in action:
        direction = "SELL"
        order_type = "SELL_LIMIT"
        entry = round(current_price + pullback_offset, 2)
        trigger = "scalp_pullback" if is_scalp else (
            "order_block" if bar.get("order_block_confirmed") else ("reject" if bar.get("at_snr_sd_edge") else "scalp")
        )
        reason = (
            f"Scalp pullback ke zona SELL LIMIT (+{pullback_offset:.2f})"
            if is_scalp
            else "Pullback ke zona SELL LIMIT (OB/resistance aktif)"
        )
    else:
        return None

    if bar.get("trend_bias") and (
        (direction == "BUY" and bar["trend_bias"] == "bearish")
        or (direction == "SELL" and bar["trend_bias"] == "bullish")
    ):
        trigger = "trend_flip"
        reason = f"Potensi perubahan arah tren ({bar['trend_bias']})"

    if is_scalp and pair.upper() == "XAUUSD":
        sl, tp = compute_scalp_sl_tp(order_type, entry, sl_pips=sl_pips, rr=rr)
    else:
        sl, tp = compute_sl_tp(order_type, entry, rr=rr)
        sl_pips = float(STOP_LOSS_PIPS)

    return {
        "pair": pair,
        "timeframe": timeframe,
        "order_type": order_type,
        "direction": direction,
        "regime": regime,
        "mode": "scalp" if is_scalp else "normal",
        "trigger": trigger,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "sl_pips": int(sl_pips),
        "reason": reason,
        "risk_pct": signal.get("risk_pct", 0.5 if is_scalp else 1.0),
        "trailing_stop": signal.get("trailing_stop", True),
    }


def build_signal_message(
    pair: str,
    timeframe: str,
    regime: str,
    candidate: dict | None,
    brake_status: str,
    action: str = "SKIP",
    reason: str = "NO_SIGNAL",
    current_price: float | None = None,
    update_ref: dict | None = None,
) -> str:
    price_line = f"Harga saat ini: <code>{current_price:.2f}</code>\n" if current_price else ""

    if action == "SEND_UPDATE":
        ref = update_ref or candidate or {}
        entry_txt = f" @ <code>{ref['entry']}</code>" if ref.get("entry") else ""
        order_txt = ref.get("order_type", "PENDING")
        return (
            f"🔄 <b>UPDATE SINYAL [{pair} | {timeframe}]</b>\n"
            f"Status/Alasan: <code>{reason}</code>\n"
            f"{price_line}"
            f"Order: <b>{order_txt}</b>{entry_txt}\n"
            f"Brake: <code>{brake_status}</code>"
        )

    if action != "SEND_NEW" or candidate is None:
        return (
            f"<b>GOLD RUN SIGNAL [{pair} | {timeframe}]</b>\n"
            f"Regime: <code>{regime}</code>\n"
            f"{price_line}"
            f"Status: <b>NO TRADE</b> (<code>{reason}</code>)\n"
            f"Brake: <code>{brake_status}</code>"
        )

    mode_tag = " ⚡SCALP" if candidate.get("mode") == "scalp" else ""
    sl_pips_label = int(candidate.get("sl_pips", STOP_LOSS_PIPS))
    return (
        f"📌 <b>{candidate['order_type']}{mode_tag} [{pair} | {timeframe}]</b>\n"
        f"Regime: <code>{regime}</code> | Trigger: <code>{candidate['trigger']}</code>\n"
        f"{price_line}"
        f"• Entry: <code>{candidate['entry']}</code>\n"
        f"• SL ({sl_pips_label} pips): <code>{candidate['sl']}</code>\n"
        f"• TP: <code>{candidate['tp']}</code>\n"
        f"• Risk: <code>{candidate['risk_pct']}%</code> | Trailing: <code>{candidate['trailing_stop']}</code>\n"
        f"• Alasan: {candidate['reason']}\n"
        f"Brake: <code>{brake_status}</code>"
    )


def main() -> None:
    strict_agent_cfg = os.getenv("STRICT_AGENT_CONFIG", "false").strip().lower() == "true"
    verify_agent_config_preflight(strict=strict_agent_cfg)

    config = load_config()
    agent_cfg = load_agent_config()
    detector = RegimeDetector(confirm_bars=3)
    brake = EmergencyBrake(config)

    pair = os.getenv("PAIR", "XAUUSD").strip().upper()
    timeframe = os.getenv("TIMEFRAME", "M5").strip().upper()
    news_impact = os.getenv("NEWS_IMPACT", "NONE").strip().upper()
    trade_mode = os.getenv("TRADE_MODE", "scalp").strip().lower()
    now_ts = int(time.time())

    prev_state = load_state()
    snap = fetch_xauusd_snapshot(pair=pair, timeframe=timeframe, state_fallback=prev_state)

    fallback_bar = {
        "atr": float(os.getenv("ATR", "1.2")),
        "avg_atr": float(os.getenv("AVG_ATR", "1.1")),
        "trend_strength": float(os.getenv("TREND_STRENGTH", "0.65")),
        "spread_pips": float(os.getenv("SPREAD_PIPS", "1.8")),
        "data_is_fresh": bool(snap.get("ok")) or (os.getenv("DATA_IS_FRESH", "true").lower() == "true"),
        "price_age_sec": float(os.getenv("PRICE_AGE_SEC", "0.0")),
        "trend_bias": os.getenv("TREND_BIAS", "bullish"),
        "liquidity_confirmed": os.getenv("LIQUIDITY_CONFIRMED", "true").lower() == "true",
        "at_snr_sd_edge": os.getenv("AT_SNR_SD_EDGE", "false").lower() == "true",
        "rsi_extreme": os.getenv("RSI_EXTREME", "false").lower() == "true",
        "edge": os.getenv("EDGE", "support"),
        "order_block_confirmed": os.getenv("ORDER_BLOCK_CONFIRMED", "true").lower() == "true",
    }

    current_price = float(os.getenv("ENTRY_PRICE", "0.0"))
    candles = []
    if snap.get("ok"):
        feed = snap["data"]
        current_price = float(feed["price"])
        candles = feed.get("candles") or []
        if "age_sec" in feed:
            fallback_bar["price_age_sec"] = float(feed["age_sec"])

    bar = derive_bar_from_candles(candles, pair, fallback_bar)
    max_spread = config["broker"]["max_spread_pips"].get(pair, 5.0)

    regime = detector.classify_bar(
        atr=bar["atr"],
        avg_atr=bar["avg_atr"],
        trend_strength=bar["trend_strength"],
        spread=bar["spread_pips"],
        max_spread=max_spread,
    )

    strategy_mod = STRATEGY_MAP.get(regime, free_fall)
    signal = strategy_mod.generate_signal(bar, config)

    # Fallback scalping hanya untuk regime aman (bukan free_fall)
    if signal is None and trade_mode == "scalp" and regime in {"calm", "ranging"}:
        try:
            from strategies import scalp

            signal = scalp.generate_signal(bar, config)
        except Exception as exc:
            print(f"[WARN] Scalp strategy fallback gagal: {exc}")

    equity = float(os.getenv("ACCOUNT_EQUITY", config["risk_management"]["account_equity_usd"]))
    peak_equity = float(os.getenv("PEAK_EQUITY", str(equity)))
    daily_pnl = float(os.getenv("DAILY_PNL", "0.0"))
    consecutive_losses = int(os.getenv("CONSECUTIVE_LOSSES", "0"))
    free_margin_pct = float(os.getenv("FREE_MARGIN_PCT", "450.0"))

    brake_ok = True
    brake_reason = "NO_SIGNAL"

    candidate = None
    sl_req = float(os.getenv("SCALP_SL_PIPS", str(STOP_LOSS_PIPS))) if trade_mode == "scalp" else float(STOP_LOSS_PIPS)
    if signal is not None and current_price > 0:
        candidate = build_limit_candidate(
            pair,
            timeframe,
            regime,
            signal,
            bar,
            current_price,
            trade_mode=trade_mode,
        )
        if candidate is not None:
            req = TradeRequest(
                pair=pair,
                direction=candidate["direction"],
                entry=candidate["entry"],
                stop_loss=sl_req,
                lot_size=float(os.getenv("LOT_SIZE", "0.01")),
                spread_pips=bar["spread_pips"],
                data_is_fresh=bar["data_is_fresh"],
            )
            brake_ok, brake_reason = brake.check_order(
                req=req,
                equity=equity,
                peak_equity=peak_equity,
                daily_pnl=daily_pnl,
                free_margin_pct=free_margin_pct,
            )

    agent_ok, agent_reason, agent_meta = check_9agent_guards(
        agent_cfg=agent_cfg,
        pair=pair,
        timeframe=timeframe,
        regime=regime,
        news_impact=news_impact,
        bar=bar,
        candidate=candidate,
        equity=equity,
        daily_pnl=daily_pnl,
        consecutive_losses=consecutive_losses,
        now_ts=now_ts,
    )
    if brake_ok and not agent_ok:
        brake_ok = False
        brake_reason = agent_reason

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_ids = [c for c in os.getenv("TELEGRAM_CHAT_IDS", "").split(",") if c.strip()]

    action = "SKIP"
    reason = snap.get("error", "NO_SIGNAL") if not snap.get("ok") else "NO_SIGNAL"

    if not brake_ok:
        reason = f"BRAKE_BLOCKED_{brake_reason}"
    elif candidate is not None and current_price > 0:
        dedup_cfg = (agent_cfg or {}).get("agents", {}).get("8_dedup_broadcaster", {})
        default_cd = int(dedup_cfg.get("dedup_window_minutes", 15)) * 60 if agent_cfg else (300 if trade_mode == "scalp" else 900)
        cooldown_sec = int(os.getenv("COOLDOWN_SEC", str(default_cd)))
        action, reason = evaluate_signal(
            signal=candidate,
            now_ts=now_ts,
            current_price=current_price,
            news_impact=news_impact,
            cooldown_sec=cooldown_sec,
        )
    elif prev_state and prev_state.get("status") == "PENDING" and news_impact == "MAJOR":
        candidate = prev_state
        action, reason = "SEND_UPDATE", "CANCELLED_MAJOR_NEWS"

    update_ref = prev_state if (action == "SEND_UPDATE" and prev_state) else candidate
    msg = build_signal_message(
        pair=pair,
        timeframe=timeframe,
        regime=regime,
        candidate=candidate if brake_ok else None,
        brake_status=brake_reason,
        action=action,
        reason=reason,
        current_price=current_price if current_price > 0 else None,
        update_ref=update_ref,
    )

    out_path = ROOT_DIR / "last_signal.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pair": pair,
                "timeframe": timeframe,
                "regime": regime,
                "mode": trade_mode,
                "price": current_price,
                "market_ok": bool(snap.get("ok")),
                "brake_ok": brake_ok,
                "brake_reason": brake_reason,
                "agent_meta": agent_meta,
                "action": action,
                "reason": reason,
                "signal": candidate if brake_ok else None,
            },
            f,
            indent=2,
        )

    append_journal_log(
        agent_cfg,
        {
            "ts": now_ts,
            "pair": pair,
            "timeframe": timeframe,
            "regime": regime,
            "action": action,
            "reason": reason,
            "status": "APPROVED" if (brake_ok and action in {"SEND_NEW", "SEND_UPDATE"}) else ("BLOCKED" if not brake_ok else "SKIP"),
            "agent_meta": agent_meta,
            "candidate": candidate if brake_ok else None,
        },
    )

    if action in {"SEND_NEW", "SEND_UPDATE"}:
        chart_sent = False
        if candidate is not None and current_price > 0:
            try:
                from bot.chart_generator import render_signal_card

                chart_path = ROOT_DIR / "state" / "signal_card.png"
                render_signal_card(
                    out_path=chart_path,
                    candidate=candidate,
                    candles=candles,
                    bar=bar,
                    current_price=current_price,
                    action=action,
                )
                chart_sent = send_telegram_photo(chart_path, msg, chat_ids, token)
            except Exception as exc:
                print(f"[WARN] Gagal render/kirim chart, fallback ke teks: {exc}")

        if not chart_sent:
            send_telegram_alert(msg, chat_ids, token)

        if candidate is not None:
            new_status = "PENDING"
            if action == "SEND_UPDATE":
                if "TRIGGERED" in reason:
                    new_status = "TRIGGERED"
                elif "CANCELLED" in reason:
                    new_status = "CANCELLED"
            save_state({
                **candidate,
                "status": new_status,
                "news_flag": news_impact,
                "ts": now_ts,
            })
    else:
        print(f"[SKIP] action={action} reason={reason} price={current_price}")


if __name__ == "__main__":
    main()
