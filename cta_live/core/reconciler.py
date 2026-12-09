from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Literal

from adapters.base import MarketSpec, PerpDexAdapter
from config import MAJORS, RuntimeConfig
from storage import StateStore

logger = logging.getLogger("cta.reconciler")


@dataclass
class PlannedOrder:
    symbol: str
    side: Literal["BUY", "SELL"]
    qty: float
    reduce_only: bool
    phase: int


def _round_down(val: float, decimals: int) -> float:
    scale = 10 ** decimals
    return math.floor(val * scale + 1e-12) / scale


def _round_price(val: float, decimals: int, round_up: bool) -> float:
    scale = 10 ** decimals
    fn = math.ceil if round_up else math.floor
    return fn(val * scale) / scale


async def execute_reconciliation(
    adapter: PerpDexAdapter,
    store: StateStore,
    rt: RuntimeConfig,
    run_id: int,
    net_targets: dict[str, float],
    exchange_positions: dict[str, float],
    specs: dict[str, MarketSpec],
) -> list[dict]:
    all_syms = sorted(set(net_targets.keys()) | set(exchange_positions.keys()))
    plans: list[PlannedOrder] = []

    for sym in all_syms:
        spec = specs.get(sym)
        if spec is None:
            logger.error("对账跳过 %s：缺少 MarketSpec 元数据", sym)
            continue

        tgt = net_targets.get(sym, 0.0)
        cur = exchange_positions.get(sym, 0.0)
        delta = tgt - cur
        if abs(delta) <= 1e-12:
            continue

        if cur != 0.0 and tgt != 0.0 and (cur * tgt < 0.0):
            q_close = _round_down(abs(cur), spec.size_decimals)
            if q_close >= max(spec.min_base_amount, 10 ** (-spec.size_decimals)):
                plans.append(PlannedOrder(sym, "SELL" if cur > 0 else "BUY", q_close, True, 0))
            q_open = _round_down(abs(tgt), spec.size_decimals)
            if q_open >= max(spec.min_base_amount, 10 ** (-spec.size_decimals)):
                plans.append(PlannedOrder(sym, "BUY" if tgt > 0 else "SELL", q_open, False, 1))
            continue

        is_reducing = (abs(tgt) < abs(cur)) and (tgt == 0.0 or cur * tgt > 0.0)
        q_ord = _round_down(abs(delta), spec.size_decimals)
        if q_ord < max(spec.min_base_amount, 10 ** (-spec.size_decimals)):
            continue

        plans.append(
            PlannedOrder(
                symbol=sym,
                side="BUY" if delta > 0 else "SELL",
                qty=q_ord,
                reduce_only=is_reducing,
                phase=0 if is_reducing else 1,
            )
        )

    plans.sort(key=lambda x: (x.phase, x.symbol))
    executed: list[dict] = []

    for plan in plans:
        spec = specs[plan.symbol]
        bbo = await adapter.fetch_bbo(spec)
        if bbo is None:
            msg = "BBO 为空，跳过发单"
            store.log_order(run_id, plan.symbol, plan.side, plan.qty, 0.0, plan.reduce_only, "SKIPPED", msg)
            executed.append({"symbol": plan.symbol, "status": "SKIPPED", "detail": msg})
            continue

        est_notional = plan.qty * bbo.mid
        is_full_close = plan.reduce_only and abs(net_targets.get(plan.symbol, 0.0)) < 1e-12
        if not is_full_close and est_notional < max(rt.reconcile_dust_usd, spec.min_quote_amount):
            continue
        if est_notional < spec.min_quote_amount and not is_full_close:
            continue

        slip_bps = rt.major_max_slip_bps if plan.symbol.upper() in MAJORS else rt.alt_max_slip_bps
        if plan.side == "BUY":
            limit_px = _round_price(bbo.best_ask * (1.0 + slip_bps / 10_000.0), spec.price_decimals, round_up=True)
        else:
            limit_px = _round_price(bbo.best_bid * (1.0 - slip_bps / 10_000.0), spec.price_decimals, round_up=False)

        coid = store.next_client_order_index()
        res = await adapter.place_ioc_order(
            spec=spec,
            side=plan.side,
            qty=plan.qty,
            limit_px=limit_px,
            reduce_only=plan.reduce_only,
            client_order_index=coid,
        )
        store.log_order(run_id, plan.symbol, plan.side, plan.qty, limit_px, plan.reduce_only, res.status, res.detail)
        logger.info(
            "[ORDER %s] %s %s qty=%s (~$%.1f) limit=%s ro=%s -> %s",
            res.status, plan.side, plan.symbol, plan.qty, est_notional, limit_px, plan.reduce_only, res.detail,
        )
        executed.append({
            "symbol": plan.symbol,
            "side": plan.side,
            "qty": plan.qty,
            "notional_usd": round(est_notional, 2),
            "limit_px": limit_px,
            "reduce_only": plan.reduce_only,
            "status": res.status,
            "detail": res.detail,
        })
        if not rt.dry_run:
            await asyncio.sleep(0.4)

    return executed
