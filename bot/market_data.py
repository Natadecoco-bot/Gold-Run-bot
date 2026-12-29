import json
import os
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional


def _http_get_json(url: str, timeout: int = 15) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "GoldRunBot/1.0 (+github-actions)",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except Exception as exc:
        print(f"[MARKET_DATA] HTTP error for {url.split('?')[0]}: {exc}")
        return None


def _timeframe_to_twelvedata(timeframe: str) -> str:
    mapping = {
        "M1": "1min",
        "M5": "5min",
        "M15": "15min",
        "M30": "30min",
        "H1": "1h",
        "H4": "4h",
    }
    return mapping.get(timeframe.upper(), "5min")


def _fetch_twelvedata_ohlc(
    api_key: str,
    pair: str = "XAUUSD",
    timeframe: str = "M5",
    outputsize: int = 60,
) -> Optional[Dict[str, Any]]:
    symbol = "XAU/USD" if pair.upper() == "XAUUSD" else pair
    interval = _timeframe_to_twelvedata(timeframe)
    query = urllib.parse.urlencode({
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": api_key,
    })
    url = f"https://api.twelvedata.com/time_series?{query}"
    payload = _http_get_json(url)
    if not payload or payload.get("status") == "error":
        if payload:
            print(f"[MARKET_DATA] TwelveData error: {payload.get('message')}")
        return None

    values = payload.get("values") or []
    if len(values) < 5:
        print("[MARKET_DATA] TwelveData candle kurang dari minimum.")
        return None

    # Urutkan dari lama ke baru agar index [-1] = candle terbaru
    candles: List[Dict[str, Any]] = []
    for row in reversed(values):
        try:
            candles.append({
                "datetime": row["datetime"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            })
        except (KeyError, TypeError, ValueError):
            continue

    if not candles:
        return None

    latest = candles[-1]
    return {
        "source": "twelvedata",
        "price": latest["close"],
        "candles": candles,
    }


def _fetch_custom_feed(feed_url: str) -> Optional[Dict[str, Any]]:
    payload = _http_get_json(feed_url)
    if not payload:
        return None

    price = payload.get("price")
    if price is None and isinstance(payload.get("data"), dict):
        price = payload["data"].get("price")

    try:
        price_val = float(price)
    except (TypeError, ValueError):
        return None

    if price_val <= 0:
        return None

    candles = payload.get("candles")
    if not isinstance(candles, list):
        candles = []

    return {
        "source": "custom_feed",
        "price": price_val,
        "candles": candles,
        "raw": payload,
    }


def fetch_xauusd_snapshot(
    pair: str = "XAUUSD",
    timeframe: str = "M5",
    state_fallback: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Mengambil data OHLC/harga XAUUSD dengan fallback aman.
    Tidak mengarang sinyal palsu jika semua sumber gagal.
    """
    td_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    feed_url = os.getenv("XAUUSD_FEED_URL", "").strip()

    # 1. Sumber utama: Twelve Data
    if td_key:
        td_data = _fetch_twelvedata_ohlc(td_key, pair=pair, timeframe=timeframe)
        if td_data:
            return {"ok": True, "data": td_data, "degraded": False}

    # 2. Fallback 1: Custom JSON feed URL
    if feed_url:
        custom_data = _fetch_custom_feed(feed_url)
        if custom_data:
            return {"ok": True, "data": custom_data, "degraded": True}

    # 3. Fallback terakhir: harga referensi dari state (HANYA untuk cek invalidasi/log, bukan sinyal baru)
    if state_fallback and state_fallback.get("entry"):
        try:
            ref_price = float(state_fallback["entry"])
            return {
                "ok": False,
                "error": "LIVE_FEED_UNAVAILABLE_USING_STATE_REF_ONLY",
                "reference_price": ref_price,
            }
        except (TypeError, ValueError):
            pass

    return {"ok": False, "error": "NO_LIVE_MARKET_DATA_AVAILABLE"}
