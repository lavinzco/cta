from __future__ import annotations

import argparse
import asyncio
import logging
import time
from datetime import datetime, timezone

from adapters.base import MarketSpec
from adapters.lighter import LighterAdapter, STEP_4H_MS
from config import MAJORS, StrategyV12BConfig, UniverseFilterConfig, load_runtime_config
from core.notify import ping_healthcheck, send_alert
from core.reconciler import execute_reconciliation
from core.strategy_v12 import compute_indicators, step_v12_portfolio
from storage import StateStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cta.runner")


def latest_closed_bar_ts_ms(now_ms: int | None = None) -> int:
    t = now_ms if now_ms is not None else int(time.time() * 1000)
    return (t // STEP_4H_MS) * STEP_4H_MS - STEP_4H_MS


def seconds_until_next_4h_run(delay_sec: int) -> float:
    now_s = time.time()
    step_s = 4 * 3600
    next_boundary = ((int(now_s) // step_s) + 1) * step_s
    return max(5.0, (next_boundary + delay_sec) - now_s)


async def ensure_universe(
    adapter: LighterAdapter, store: StateStore, ucfg: UniverseFilterConfig, force: bool = False
) -> list[MarketSpec]:
    last_ms = int(store.get_meta("last_universe_ts_ms", "0") or "0")
    age_days = (time.time() * 1000 - last_ms) / 86_400_000.0
    cached = store.load_universe()
    if (not force) and cached and age_days < ucfg.refresh_interval_days:
        return [
            MarketSpec(
                symbol=r["symbol"],
                market_id=int(r["market_id"]),
                vol_24h_usd=float(r["vol_24h_usd"]),
                spread_bps=float(r["spread_bps"]),
                max_1k_slip_bps=float(r["max_1k_slip_bps"]),
                size_decimals=int(r["size_decimals"]),
                price_decimals=int(r["price_decimals"]),
                min_base_amount=float(r["min_base_amount"]),
                min_quote_amount=float(r["min_quote_amount"]),
            )
            for r in cached
        ]
    fresh = await adapter.discover_universe()
    if fresh:
        store.save_universe([vars(x) for x in fresh])
        return fresh
    if cached:
        logger.warning("标的池刷新返回空列表，沿用旧缓存 (%d 币)", len(cached))
        return await ensure_universe(adapter, store, ucfg, force=False)
    raise RuntimeError("标的池为空且无可用缓存")


async def run_one_cycle(
    adapter: LighterAdapter,
    store: StateStore,
    scfg: StrategyV12BConfig,
    ucfg: UniverseFilterConfig,
    force_universe: bool = False,
    force_reprocess: bool = False,
) -> None:
    bar_ts_ms = latest_closed_bar_ts_ms()
    bar_str = datetime.fromtimestamp(bar_ts_ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    last_bar_ms = int(store.get_meta("last_bar_ts_ms", "0") or "0")
    if (not force_reprocess) and bar_ts_ms <= last_bar_ms:
        logger.info("最新闭合 4H 柱 %s 已处理，跳过重复执行", bar_str)
        await ping_healthcheck(adapter.rt, ok=True)
        return

    universe = await ensure_universe(adapter, store, ucfg, force=force_universe)
    specs: dict[str, MarketSpec] = {m.symbol: m for m in universe}

    prev_sleeves = store.load_sleeve_positions()
    paper_net: dict[str, float] = {}
    held_syms: set[str] = set()
    for sym_map in prev_sleeves.values():
        for sym, sp in sym_map.items():
            held_syms.add(sym)
            paper_net[sym] = paper_net.get(sym, 0.0) + sp.qty

    missing_syms = [s for s in held_syms if s not in specs]
    if missing_syms:
        specs.update(await adapter.fetch_market_specs_by_symbols(missing_syms))

    id_to_symbol = {m.market_id: m.symbol for m in specs.values()}
    acct = await adapter.get_account_state(id_to_symbol=id_to_symbol, fallback_positions=paper_net)

    orphan_syms = [s for s in acct.positions if s not in specs]
    if orphan_syms:
        specs.update(await adapter.fetch_market_specs_by_symbols(orphan_syms))

    dc_lens = [n for _, n in scfg.sleeves]
    indicators = {}
    funding_means: dict[str, tuple[float, float]] = {}
    for sym, spec in specs.items():
        candles = await adapter.fetch_closed_candles_4h(spec, end_closed_ts_ms=bar_ts_ms, limit=150)
        ind = compute_indicators(candles, dc_lens=dc_lens, atr_len=scfg.atr_len)
        if ind is not None:
            indicators[sym] = ind
        if sym.upper() in MAJORS:
            funding_means[sym] = await adapter.fetch_funding_means(spec, end_ts_ms=bar_ts_ms + STEP_4H_MS)

    prev_hwm = float(store.get_meta("hwm", str(acct.equity_usd)) or acct.equity_usd)
    prev_cb = store.get_meta("cb_state", "NORMAL") or "NORMAL"

    decision = step_v12_portfolio(
        cfg=scfg,
        bar_ts_ms=bar_ts_ms,
        total_equity=acct.equity_usd,
        prev_hwm=prev_hwm,
        prev_cb_state=prev_cb,
        prev_sleeves=prev_sleeves,
        universe_ranked=universe,
        indicators=indicators,
        funding_means=funding_means,
    )

    mode_str = "DRY_RUN" if adapter.rt.dry_run else f"LIVE_{adapter.rt.network.upper()}"
    run_id = store.log_reconcile_run(
        bar_ts_ms=bar_ts_ms,
        mode=mode_str,
        equity=acct.equity_usd,
        hwm=decision.hwm,
        dd_pct=decision.dd_pct,
        cb_state=decision.cb_state,
        gross_lev=decision.gross_lev_est,
        orders_sent=0,
        payload={
            "events": decision.events,
            "net_targets": decision.net_targets,
            "exchange_before": acct.positions,
        },
    )

    orders = await execute_reconciliation(
        adapter=adapter,
        store=store,
        rt=adapter.rt,
        run_id=run_id,
        net_targets=decision.net_targets,
        exchange_positions=acct.positions,
        specs=specs,
    )
    store.update_reconcile_orders_sent(run_id, len(orders))

    store.save_sleeve_positions(decision.new_sleeves)
    store.set_meta("hwm", f"{decision.hwm:.6f}")
    store.set_meta("cb_state", decision.cb_state)
    store.set_meta("last_bar_ts_ms", str(bar_ts_ms))

    post_pos = acct.positions
    if (not adapter.rt.dry_run) and orders:
        await asyncio.sleep(2.0)
        post_acct = await adapter.get_account_state(id_to_symbol=id_to_symbol, fallback_positions=decision.net_targets)
        post_pos = post_acct.positions

    summary_lines = [
        f"Bar: {bar_str} | Mode: {mode_str} ({'PAPER' if acct.is_paper else 'EXCHANGE'})",
        f"Equity: ${acct.equity_usd:,.2f} | HWM: ${decision.hwm:,.2f} | DD: {decision.dd_pct:.2f}% | CB: {decision.cb_state}",
        f"Est Gross Lev: {decision.gross_lev_est:.2f}x | Active Targets: {len(decision.net_targets)} | Orders: {len(orders)}",
    ]
    if decision.events:
        summary_lines.append("Signals:\n- " + "\n- ".join(decision.events[:12]))
    if orders:
        summary_lines.append(
            "Orders:\n- "
            + "\n- ".join(f"{o['side']} {o['symbol']} qty={o['qty']} (~${o['notional_usd']}) [{o['status']}]" for o in orders)
        )
    if (not adapter.rt.dry_run) and orders:
        summary_lines.append(f"Post-Check Positions: {post_pos}")

    summary_txt = "\n".join(summary_lines)
    logger.info("\n" + summary_txt)
    await send_alert(adapter.rt, f"[Lighter CTA V1.2-B] {mode_str}", summary_txt)
    await ping_healthcheck(adapter.rt, ok=True)


async def async_main() -> None:
    parser = argparse.ArgumentParser(description="Lighter CTA V1.2-B 实盘/仿真对账守护进程")
    parser.add_argument("--live", action="store_true", help="开启实盘（仍需配合双环境变量授权）")
    parser.add_argument("--once", action="store_true", help="仅执行单次 4H 对账周期后退出")
    parser.add_argument("--force-reprocess", action="store_true", help="允许对同一根已闭合 4H 柱重跑（仅限测试）")
    parser.add_argument("--refresh-universe", action="store_true", help="强制立即重扫 Lighter 标的池")
    parser.add_argument("--check-account", action="store_true", help="仅做只读账户与签名客户端自检")
    parser.add_argument("--unlock-halt", action="store_true", help="人工排查后解除 HALTED 停机锁")
    parser.add_argument("--reset-hwm", type=float, default=None, help="配合 --unlock-halt 重置高水位基线")
    args = parser.parse_args()

    rt = load_runtime_config(cli_live=args.live)
    scfg = StrategyV12BConfig()
    ucfg = UniverseFilterConfig()
    store = StateStore(rt.db_path)

    if args.unlock_halt:
        store.set_meta("cb_state", "NORMAL")
        if args.reset_hwm is not None:
            store.set_meta("hwm", f"{args.reset_hwm:.6f}")
        logger.warning("已手动解除 HALTED 锁 (cb_state=NORMAL, reset_hwm=%s)", args.reset_hwm)
        store.close()
        return

    adapter = LighterAdapter(rt, ucfg)
    await adapter.connect()
    try:
        if args.check_account:
            specs = await adapter.fetch_market_specs_by_symbols(["BTC", "ETH", "SOL"])
            id_to_symbol = {m.market_id: m.symbol for m in specs.values()}
            acct = await adapter.get_account_state(id_to_symbol=id_to_symbol, fallback_positions={})
            logger.info(
                "账户只读自检通过 -> equity=$%.2f | is_paper=%s | positions=%s",
                acct.equity_usd, acct.is_paper, acct.positions,
            )
            return

        if args.once:
            await run_one_cycle(
                adapter, store, scfg, ucfg,
                force_universe=args.refresh_universe,
                force_reprocess=args.force_reprocess,
            )
            return

        logger.info("启动 CTA V1.2-B 4H 守护进程 (dry_run=%s, network=%s)", rt.dry_run, rt.network)
        await run_one_cycle(adapter, store, scfg, ucfg, force_universe=args.refresh_universe)
        while True:
            wait_s = seconds_until_next_4h_run(rt.bar_close_delay_sec)
            logger.info("等待下一根 4H 收盘，休眠 %.0f 秒...", wait_s)
            await asyncio.sleep(wait_s)
            try:
                await run_one_cycle(adapter, store, scfg, ucfg)
            except Exception as exc:
                logger.exception("4H 周期执行异常: %s", exc)
                await send_alert(rt, "[CRITICAL] CTA V1.2-B 执行异常", str(exc))
                await ping_healthcheck(rt, ok=False)
    finally:
        await adapter.close()
        store.close()


if __name__ == "__main__":
    asyncio.run(async_main())
