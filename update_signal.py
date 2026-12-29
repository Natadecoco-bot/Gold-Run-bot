import json
import os
import sys
from pathlib import Path
from urllib import request, parse

# Pastikan root folder aurum_forex_fund ada di sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bot.regime_detector import RegimeDetector
from bot.risk_guard import EmergencyBrake, TradeRequest
from strategies import calm, ranging, nervous, free_fall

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
        "default_stop_loss_pips": 40,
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


def build_signal_message(pair: str, timeframe: str, regime: str, signal: dict | None, brake_status: str) -> str:
    if signal is None:
        return (
            f"<b>AURUM SIGNAL [{pair} | {timeframe}]</b>\n"
            f"Regime: <code>{regime}</code>\n"
            f"Status: <b>NO TRADE</b> (menunggu setup valid)\n"
            f"Brake: <code>{brake_status}</code>"
        )
    return (
        f"<b>AURUM SIGNAL [{pair} | {timeframe}]</b>\n"
        f"Regime: <code>{regime}</code>\n"
        f"Action: <b>{signal['action']}</b>\n"
        f"SL: <code>{signal['sl_pips']} pips</code> | Risk: <code>{signal['risk_pct']}%</code>\n"
        f"Trailing Stop: <code>{signal['trailing_stop']}</code>\n"
        f"Brake: <code>{brake_status}</code>"
    )


def main() -> None:
    config = load_config()
    detector = RegimeDetector(confirm_bars=3)
    brake = EmergencyBrake(config)

    # Contoh input market bar (ganti dengan data feed asli dari broker/API Anda)
    pair = os.getenv("PAIR", "XAUUSD")
    timeframe = os.getenv("TIMEFRAME", "M5")

    bar = {
        "atr": float(os.getenv("ATR", "1.2")),
        "avg_atr": float(os.getenv("AVG_ATR", "1.1")),
        "trend_strength": float(os.getenv("TREND_STRENGTH", "0.65")),
        "spread_pips": float(os.getenv("SPREAD_PIPS", "1.8")),
        "data_is_fresh": os.getenv("DATA_IS_FRESH", "true").lower() == "true",
        "trend_bias": os.getenv("TREND_BIAS", "bullish"),
        "liquidity_confirmed": os.getenv("LIQUIDITY_CONFIRMED", "true").lower() == "true",
        "at_snr_sd_edge": os.getenv("AT_SNR_SD_EDGE", "false").lower() == "true",
        "rsi_extreme": os.getenv("RSI_EXTREME", "false").lower() == "true",
        "edge": os.getenv("EDGE", "support"),
        "order_block_confirmed": os.getenv("ORDER_BLOCK_CONFIRMED", "true").lower() == "true",
    }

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

    equity = float(os.getenv("ACCOUNT_EQUITY", config["risk_management"]["account_equity_usd"]))
    peak_equity = float(os.getenv("PEAK_EQUITY", str(equity)))
    daily_pnl = float(os.getenv("DAILY_PNL", "0.0"))
    free_margin_pct = float(os.getenv("FREE_MARGIN_PCT", "450.0"))

    brake_ok = True
    brake_reason = "NO_SIGNAL"

    if signal is not None:
        req = TradeRequest(
            pair=pair,
            direction=signal["action"],
            entry=float(os.getenv("ENTRY_PRICE", "0.0")),
            stop_loss=float(signal["sl_pips"]),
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

    final_signal = signal if brake_ok else None
    msg = build_signal_message(pair, timeframe, regime, final_signal, brake_reason)

    # Simpan snapshot sinyal terakhir ke JSON (berguna untuk GitHub Actions / repo)
    out_path = ROOT_DIR / "last_signal.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pair": pair,
                "timeframe": timeframe,
                "regime": regime,
                "brake_ok": brake_ok,
                "brake_reason": brake_reason,
                "signal": final_signal,
            },
            f,
            indent=2,
        )

    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_ids = [c for c in os.getenv("TELEGRAM_CHAT_IDS", "").split(",") if c.strip()]
    send_telegram_alert(msg, chat_ids, token)


if __name__ == "__main__":
    main()
