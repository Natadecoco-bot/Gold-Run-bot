from collections import deque

class RegimeDetector:
    """Causal (no-lookahead) 4-regime classifier with 3-bar confirmation."""
    def __init__(self, confirm_bars: int = 3):
        self.confirm_bars = confirm_bars
        self.current_regime = "ranging"
        self.pending = deque(maxlen=confirm_bars)

    def classify_bar(self, atr: float, avg_atr: float, trend_strength: float, spread: float, max_spread: float) -> str:
        # 1. Free fall / extreme spike condition
        if atr > avg_atr * 2.2 or spread > max_spread:
            raw = "free_fall"
        # 2. Nervous / high volatility
        elif atr > avg_atr * 1.4:
            raw = "nervous"
        # 3. Calm / clean trend
        elif trend_strength >= 0.6:
            raw = "calm"
        # 4. Ranging / mean-reversion
        else:
            raw = "ranging"

        self.pending.append(raw)
        if len(self.pending) == self.confirm_bars and all(r == raw for r in self.pending):
            self.current_regime = raw
        return self.current_regime
