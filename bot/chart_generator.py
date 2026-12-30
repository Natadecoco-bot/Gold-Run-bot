from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def _calc_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    if len(closes) < 2:
        return np.full_like(closes, 50.0, dtype=float)
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    rsi = np.full(len(closes), 50.0, dtype=float)
    if len(closes) <= period:
        return rsi

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rs = avg_gain / avg_loss if avg_loss > 1e-9 else 100.0
        rsi[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _estimate_confluence(bar: dict[str, Any]) -> int:
    checks = [
        bool(bar.get("data_is_fresh", True)),
        bool(bar.get("liquidity_confirmed", False)),
        bool(bar.get("at_snr_sd_edge", False)),
        bool(bar.get("order_block_confirmed", False)),
        float(bar.get("spread_pips", 99.0)) <= 3.5,
    ]
    return sum(1 for c in checks if c)


def render_signal_card(
    out_path: Path,
    candidate: dict[str, Any],
    candles: list[dict[str, Any]],
    bar: dict[str, Any],
    current_price: float,
    action: str = "SEND_NEW",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pair = str(candidate.get("pair", "XAUUSD"))
    timeframe = str(candidate.get("timeframe", "M5"))
    regime = str(candidate.get("regime", "ranging"))
    order_type = str(candidate.get("order_type", "BUY_LIMIT"))
    is_buy = "BUY" in order_type.upper()

    entry = float(candidate["entry"])
    sl = float(candidate["sl"])
    tp1 = float(candidate["tp"])
    sl_pips = int(candidate.get("sl_pips", 25))
    risk_pct = float(candidate.get("risk_pct", 0.5))

    # TP2 estimasi 1.5x jarak TP1 dari entry (atau 1.2x untuk SELL)
    tp_dist = abs(tp1 - entry)
    tp2 = round(entry + tp_dist * 1.6, 2) if is_buy else round(entry - tp_dist * 1.6, 2)
    tp2_delta = (tp2 - entry) if is_buy else (entry - tp2)

    # Zona Entry & OB/Pullback
    zone_half = max(0.35, abs(entry - current_price) * 0.65)
    entry_low = round(min(entry, current_price) - zone_half * 0.3, 2)
    entry_high = round(max(entry, current_price) + zone_half * 0.3, 2)
    if is_buy:
        zone_low, zone_high = round(entry - 0.8, 2), round(entry, 2)
        liq_price = round(entry - 0.35, 2)
        ob_low, ob_high = round(sl - 0.7, 2), round(sl + 0.3, 2)
        liq_label = f"LIQ: Equal Lows Pool {liq_price:.2f}"
        ob_label = f"OB / Pullback Zone [{ob_low:.2f} - {ob_high:.2f}]"
    else:
        zone_low, zone_high = round(entry, 2), round(entry + 0.8, 2)
        liq_price = round(entry + 0.35, 2)
        ob_low, ob_high = round(sl - 0.3, 2), round(sl + 0.7, 2)
        liq_label = f"LIQ: Equal Highs Pool {liq_price:.2f}"
        ob_label = f"OB / Pullback Zone [{ob_low:.2f} - {ob_high:.2f}]"

    # Siapkan candle (fallback sintetis jika feed kosong)
    if candles and len(candles) >= 20:
        sub = candles[-45:]
        opens = np.array([float(c["open"]) for c in sub], dtype=float)
        highs = np.array([float(c["high"]) for c in sub], dtype=float)
        lows = np.array([float(c["low"]) for c in sub], dtype=float)
        closes = np.array([float(c["close"]) for c in sub], dtype=float)
    else:
        rng = np.random.default_rng(42)
        n = 45
        base = current_price if current_price > 0 else entry
        closes = base + np.cumsum(rng.normal(0.0, 1.4, size=n))
        closes[-1] = current_price if current_price > 0 else entry
        opens = np.roll(closes, 1)
        opens[0] = closes[0] - 0.4
        highs = np.maximum(opens, closes) + rng.uniform(0.2, 1.8, size=n)
        lows = np.minimum(opens, closes) - rng.uniform(0.2, 1.8, size=n)

    rsi_vals = _calc_rsi(closes, period=14)
    confluency = _estimate_confluence(bar)
    wib_now = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M WIB")

    # Warna tema gelap
    bg_outer = "#0d1117"
    bg_panel = "#11161f"
    grid_color = "#1f2937"
    text_main = "#e6edf3"
    text_muted = "#9ca3af"
    bull_col = "#10b981"
    bear_col = "#ef4444"
    entry_col = "#f59e0b"
    sl_col = "#ef4444"
    tp_col = "#10b981"
    liq_col = "#38bdf8"
    ob_col = "#6366f1"

    fig = plt.figure(figsize=(8.2, 14.2), dpi=130, facecolor=bg_outer)
    gs = fig.add_gridspec(
        nrows=4,
        ncols=1,
        height_ratios=[1.15, 7.2, 1.8, 2.2],
        hspace=0.14,
        left=0.06,
        right=0.86,
        top=0.96,
        bottom=0.03,
    )

    # 1. Header Banner
    ax_hdr = fig.add_subplot(gs[0])
    ax_hdr.set_facecolor("#161b22")
    ax_hdr.set_xticks([])
    ax_hdr.set_yticks([])
    for sp in ax_hdr.spines.values():
        sp.set_edgecolor(entry_col)
        sp.set_linewidth(1.2)
    mode_txt = "⚡ SCALP" if candidate.get("mode") == "scalp" else "MODE"
    title_txt = f"GOLD RUN BOT  |  {pair} - {timeframe}  |  {mode_txt} {order_type.replace('_', ' ')}"
    sub_txt = f"Konfluensi: {confluency}/5  |  Time: {wib_now}  |  Regime: {regime}"
    ax_hdr.text(0.5, 0.64, title_txt, color="#fbbf24", fontsize=12.5, fontweight="bold", ha="center", va="center")
    ax_hdr.text(0.5, 0.26, sub_txt, color=text_muted, fontsize=9.8, ha="center", va="center")

    # 2. Main Candlestick Chart
    ax = fig.add_subplot(gs[1])
    ax.set_facecolor(bg_panel)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors=text_main, labelsize=9.5)
    ax.set_xticks([])
    ax.grid(axis="y", color=grid_color, linestyle="-", linewidth=0.6, alpha=0.7)
    for sp in ax.spines.values():
        sp.set_color("#30363d")

    xs = np.arange(len(closes))
    for i in range(len(closes)):
        col = bull_col if closes[i] >= opens[i] else bear_col
        ax.vlines(xs[i], lows[i], highs[i], color=col, linewidth=1.1, zorder=2)
        body_y = min(opens[i], closes[i])
        body_h = max(0.08, abs(closes[i] - opens[i]))
        ax.add_patch(patches.Rectangle((xs[i] - 0.34, body_y), 0.68, body_h, facecolor=col, edgecolor=col, zorder=3))

    x_min, x_max = -1.0, len(closes) + 1.0
    ax.set_xlim(x_min, x_max)

    # Zona & Garis
    ax.axhspan(min(tp1, tp2), max(tp1, tp2), color=tp_col, alpha=0.14, zorder=1)
    ax.axhline(tp1, color=tp_col, linestyle="--", linewidth=1.2, zorder=4)
    ax.axhline(tp2, color=tp_col, linestyle="-", linewidth=1.4, zorder=4)

    ax.axhspan(zone_low, zone_high, color=entry_col, alpha=0.18, zorder=1)
    ax.axhline(entry, color=entry_col, linestyle="-", linewidth=1.6, zorder=5)

    ax.axhline(sl, color=sl_col, linestyle="--", linewidth=1.5, zorder=5)
    ax.axhline(liq_price, color=liq_col, linestyle="-.", linewidth=1.1, zorder=4)
    ax.axhspan(ob_low, ob_high, color=ob_col, alpha=0.16, zorder=1)

    # Label zona di sisi kiri chart
    ax.text(
        0.02, entry,
        f" {order_type.replace('_', ' ')} ZONE ({zone_low:.2f} - {zone_high:.2f}) ",
        color="#111827", backgroundcolor=entry_col, fontsize=8.5, fontweight="bold", va="center", zorder=6,
    )
    ax.text(
        0.02, liq_price,
        f" {liq_label} ",
        color="#e0f2fe", backgroundcolor="#0c4a6e", fontsize=8.0, va="center", zorder=6,
    )
    ax.text(
        0.02, sl,
        f" SL: {sl:.2f} ({sl_pips} pips) ",
        color="#fee2e2", backgroundcolor="#7f1d1d", fontsize=8.2, fontweight="bold", va="center", zorder=6,
    )
    ax.text(
        0.02, (ob_low + ob_high) / 2,
        f" {ob_label} ",
        color="#e0e7ff", backgroundcolor="#312e81", fontsize=8.0, va="center", zorder=6,
    )

    # Badge harga di sumbu kanan
    ax.text(
        1.01, tp2, f" TP2: {tp2:.2f}\n ({tp2_delta:+.2f}) ",
        transform=ax.get_yaxis_transform(), color="#052e16", backgroundcolor=tp_col,
        fontsize=8.2, fontweight="bold", va="center", ha="left",
    )
    ax.text(
        1.01, tp1, f" TP1: {tp1:.2f} ",
        transform=ax.get_yaxis_transform(), color="#052e16", backgroundcolor="#34d399",
        fontsize=8.0, fontweight="bold", va="center", ha="left",
    )
    ax.text(
        1.01, entry, f" ENTRY: {entry:.2f} ",
        transform=ax.get_yaxis_transform(), color="#111827", backgroundcolor=entry_col,
        fontsize=8.5, fontweight="bold", va="center", ha="left",
    )
    ax.text(
        1.01, sl, f" SL {sl:.2f} ",
        transform=ax.get_yaxis_transform(), color="#ffffff", backgroundcolor=sl_col,
        fontsize=8.3, fontweight="bold", va="center", ha="left",
    )

    # Penyesuaian batas Y agar semua zona muat
    all_prices = np.concatenate([lows, highs, np.array([entry, sl, tp1, tp2, ob_low, ob_high])])
    pad = max(2.5, (np.max(all_prices) - np.min(all_prices)) * 0.08)
    ax.set_ylim(float(np.min(all_prices) - pad), float(np.max(all_prices) + pad))

    # 3. RSI (14) Panel
    ax_rsi = fig.add_subplot(gs[2])
    ax_rsi.set_facecolor(bg_panel)
    ax_rsi.yaxis.tick_right()
    ax_rsi.set_yticks([30, 50, 70])
    ax_rsi.tick_params(axis="y", colors=text_muted, labelsize=8.5)
    ax_rsi.set_xticks([])
    ax_rsi.set_ylabel("RSI (14)", color=text_muted, fontsize=8.5)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.axhline(70, color="#4b5563", linestyle="--", linewidth=0.8)
    ax_rsi.axhline(50, color="#374151", linestyle=":", linewidth=0.8)
    ax_rsi.axhline(30, color="#4b5563", linestyle="--", linewidth=0.8)
    ax_rsi.plot(xs, rsi_vals, color="#60a5fa", linewidth=1.4)
    for sp in ax_rsi.spines.values():
        sp.set_color("#30363d")

    # 4. Summary Footer Card
    ax_ftr = fig.add_subplot(gs[3])
    ax_ftr.set_facecolor("#161b22")
    ax_ftr.set_xticks([])
    ax_ftr.set_yticks([])
    for sp in ax_ftr.spines.values():
        sp.set_edgecolor(entry_col)
        sp.set_linewidth(1.1)

    status_txt = "PENDING LIMIT" if action == "SEND_NEW" else "UPDATED"
    lines = [
        f"⚡ SCALP SIGNAL DETECTED",
        f"• Pair: {pair} | {timeframe}",
        f"• Setup: {order_type.replace('_', ' ').title()} @ {entry:.2f}",
        f"• Stop Loss: {sl:.2f} ({sl_pips} pips)",
        f"• Take Profit: {tp1:.2f} / {tp2:.2f}",
        f"• Risk: {risk_pct:.1f}% | Status: {status_txt}",
    ]
    y_pos = 0.86
    for idx, ln in enumerate(lines):
        col = "#fbbf24" if idx == 0 else text_main
        fw = "bold" if idx == 0 else "normal"
        ax_ftr.text(0.03, y_pos, ln, color=col, fontsize=9.8, fontweight=fw, va="top")
        y_pos -= 0.155

    fig.savefig(out_path, facecolor=bg_outer)
    plt.close(fig)
    return out_path
