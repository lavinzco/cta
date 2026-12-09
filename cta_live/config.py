from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MAJORS: frozenset[str] = frozenset({"BTC", "ETH", "SOL"})


@dataclass(frozen=True)
class StrategyV12BConfig:
    """CTA V1.2-B 冻结参数契约（禁止在实盘期随意微调）。"""
    sleeves: tuple[tuple[str, int], ...] = (("S60", 60), ("S100", 100))
    atr_len: int = 20
    atr_stop_mult: float = 3.0
    # 主流核心 (BTC/ETH/SOL)
    major_risk_per_trade: float = 0.015
    major_max_single_pct: float = 0.35
    # 山寨卫星（纯多）
    alt_risk_mult: float = 0.40            # 0.40 * 1.5% = 0.60%
    alt_max_single_pct: float = 0.20
    max_alt_positions: int = 4             # 单子通道山寨最大并发数
    max_alt_gross_lev: float = 0.65        # 单子通道山寨合计杠杆上限
    alt_short_scale: float = 0.0           # 山寨纯多
    # 组合硬约束
    max_positions: int = 8
    max_leverage: float = 1.80
    max_drift_lev: float = 2.00            # 漂移超 2.0x 自动缩回 1.8x
    min_order_usd: float = 15.0
    # 主流空头极端负费率拦截（每小时小数）
    short_fr_block_24h: float = -0.00015
    short_fr_block_4h: float = -0.00025
    # 账户级代码熔断
    dd_half_trigger: float = 0.35
    dd_half_recover: float = 0.20
    dd_halt_trigger: float = 0.45


@dataclass(frozen=True)
class UniverseFilterConfig:
    top_n_scan: int = 45
    min_vol_24h_usd: float = 1_000_000.0
    probe_notional_usd: float = 1_000.0
    max_spread_bps: float = 5.0
    max_slip_bps: float = 8.0
    min_listing_days: int = 60
    refresh_interval_days: int = 7


@dataclass(frozen=True)
class RuntimeConfig:
    venue: str
    network: str                           # "testnet" | "mainnet"
    dry_run: bool
    paper_equity_usd: float
    db_path: Path
    # Lighter 鉴权（仅从进程环境变量读取，严禁写入仓库）
    lighter_account_index: int | None
    lighter_api_key_index: int | None
    lighter_api_private_key: str
    # 执行保护
    major_max_slip_bps: float = 25.0       # IOC 限价保护带（主流）
    alt_max_slip_bps: float = 40.0         # IOC 限价保护带（山寨）
    reconcile_dust_usd: float = 15.0       # 非清仓场景小于此差额不抖动发单
    bar_close_delay_sec: int = 25          # 4H 整点后缓冲 25 秒等交易所落盘
    # 监控告警
    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    healthcheck_url: str = ""


def load_runtime_config(cli_live: bool) -> RuntimeConfig:
    env_dry = os.getenv("CTA_DRY_RUN", "true").strip().lower() != "false"
    confirm = os.getenv("CONFIRM_LIVE_CTA", "").strip() == "YES_I_UNDERSTAND"
    # 三重安全闸门：CLI --live + CTA_DRY_RUN=false + CONFIRM_LIVE_CTA=YES_I_UNDERSTAND
    is_live = bool(cli_live and (not env_dry) and confirm)
    if cli_live and not is_live:
        raise RuntimeError(
            "实盘拦截：开启实盘必须同时满足 --live、"
            "CTA_DRY_RUN=false 与 CONFIRM_LIVE_CTA=YES_I_UNDERSTAND"
        )

    acct_raw = os.getenv("LIGHTER_ACCOUNT_INDEX", "").strip()
    key_idx_raw = os.getenv("LIGHTER_API_KEY_INDEX", "").strip()
    priv_key = os.getenv("LIGHTER_API_PRIVATE_KEY", "").strip()

    acct_idx = int(acct_raw) if acct_raw else None
    key_idx = int(key_idx_raw) if key_idx_raw else None
    if is_live:
        if acct_idx is None or key_idx is None or not priv_key:
            raise RuntimeError("实盘模式缺少 LIGHTER_ACCOUNT_INDEX / LIGHTER_API_KEY_INDEX / LIGHTER_API_PRIVATE_KEY")
        if not (4 <= key_idx <= 254):
            raise RuntimeError(f"LIGHTER_API_KEY_INDEX={key_idx} 非法：0–3 为网页/移动端保留，程序须使用 4–254")

    return RuntimeConfig(
        venue=os.getenv("CTA_VENUE", "lighter").strip().lower(),
        network=os.getenv("LIGHTER_NETWORK", "mainnet").strip().lower(),
        dry_run=not is_live,
        paper_equity_usd=float(os.getenv("CTA_PAPER_EQUITY_USD", "2500.0")),
        db_path=Path(os.getenv("CTA_DB_PATH", "state/cta_v12.sqlite3")),
        lighter_account_index=acct_idx,
        lighter_api_key_index=key_idx,
        lighter_api_private_key=priv_key,
        major_max_slip_bps=float(os.getenv("CTA_MAJOR_SLIP_BPS", "25.0")),
        alt_max_slip_bps=float(os.getenv("CTA_ALT_SLIP_BPS", "40.0")),
        reconcile_dust_usd=float(os.getenv("CTA_DUST_USD", "15.0")),
        bar_close_delay_sec=int(os.getenv("CTA_BAR_DELAY_SEC", "25")),
        discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", "").strip(),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        healthcheck_url=os.getenv("HEALTHCHECK_URL", "").strip(),
    )
