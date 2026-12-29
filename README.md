# Gold-Run-bot

Autonomous XAUUSD signal bot running on GitHub Actions, separated from Aurum bot (no Cloudflare Workers or Telegram menu dependency).

## Structure
- `bot/`: `update_signal.py`, `regime_detector.py`, `risk_guard.py`
- `config/`: `forex_fund.yaml`
- `strategies/`: `__init__.py`, `calm.py`, `ranging.py`, `nervous.py`, `free_fall.py`
- `.github/workflows/fund_signal.yml`: scheduled & manual (`workflow_dispatch`) runner

## Required GitHub Secrets
- `FUND_BOT_TOKEN`
- `FUND_CHAT_IDS`
