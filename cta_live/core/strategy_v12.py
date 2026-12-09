from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adapters.base import Candle4H, MarketSpec
from config import MAJORS, StrategyV12BConfig
from storage import SleevePos


@dataclass
class BarIndicators:
    close: float
    high: float
    low: float
    atr: float
    dc_hi: dict[int, float]
    dc_lo: dict[int, float]


@dataclass
class StrategyDecision:
    new_sleeves: dict[str, dict[str, SleevePos]]
    net_targets: dict[str, float]
    hwm: float
    dd_pct: float
    cb_state: str
    gross_lev_est: float
    events: list[str]


def compute_indicators(
    candles: list[Candle4H], dc_lens: list[int], atr_len: int
) -> BarIndicators | None:
    need = max(max(dc_lens) + 1, atr_len + 1)
    if len(candles) < need:
        return None
    h = np.array([c.high for c in candles], dtype=np.float64)
    l = np.array([c.low for c in candles], dtype=np.float64)
    c = np.array([c.close for c in candles], dtype=np.float64)

    tr = np.empty_like(c)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    atr_now = float(np.mean(tr[-atr_len:]))
    if not np.isfinite(atr_now) or atr_now <= 0.0:
        return None

    dc_hi = {n: float(np.max(h[-(n + 1) : -1])) for n in dc_lens}
    dc_lo = {n: float(np.min(l[-(n + 1) : -1])) for n in dc_lens}
    return BarIndicators(
        close=float(c[-1]),
        high=float(h[-1]),
        low=float(l[-1]),
        atr=atr_now,
        dc_hi=dc_hi,
        dc_lo=dc_lo,
    )


def step_v12_portfolio(
    cfg: StrategyV12BConfig,
    bar_ts_ms: int,
    total_equity: float,
    prev_hwm: float,
    prev_cb_state: str,
    prev_sleeves: dict[str, dict[str, SleevePos]],
    universe_ranked: list[MarketSpec],
    indicators: dict[str, BarIndicators],
    funding_means: dict[str, tuple[float, float]],
) -> StrategyDecision:
    events: list[str] = []
    sleeves: dict[str, dict[str, SleevePos]] = {
        sname: {sym: SleevePos(**vars(sp)) for sym, sp in prev_sleeves.get(sname, {}).items()}
        for sname, _ in cfg.sleeves
    }

    hwm = max(prev_hwm, total_equity) if total_equity > 0 else prev_hwm
    dd = (1.0 - total_equity / hwm) if hwm > 1e-9 else 0.0
    cb_state = prev_cb_state

    # 1) 账户级 35%/45% 代码级硬熔断
    if cb_state == "HALTED" or dd >= cfg.dd_halt_trigger or total_equity <= 10.0:
        if cb_state != "HALTED":
            events.append(f"CRITICAL_CB_HALT_45 dd={dd*100:.2f}% eq={total_equity:.2f} hwm={hwm:.2f}")
        cb_state = "HALTED"
        for sname in sleeves:
            sleeves[sname].clear()
        return StrategyDecision(
            new_sleeves=sleeves,
            net_targets={},
            hwm=hwm,
            dd_pct=dd * 100.0,
            cb_state=cb_state,
            gross_lev_est=0.0,
            events=events,
        )

    if cb_state == "NORMAL" and dd >= cfg.dd_half_trigger:
        cb_state = "HALF"
        events.append(f"WARN_CB_HALF_35 dd={dd*100:.2f}% 所有通道持仓减半")
        for sname in sleeves:
            for sp in sleeves[sname].values():
                sp.qty *= 0.5
    elif cb_state == "HALF" and dd <= cfg.dd_half_recover:
        cb_state = "NORMAL"
        events.append(f"INFO_CB_RECOVER dd={dd*100:.2f}% 恢复满仓风险预算")

    risk_scale = 0.5 if cb_state == "HALF" else 1.0
    sub_eq = total_equity / len(cfg.sleeves)
    active_syms = {m.symbol for m in universe_ranked}

    # 2) 逐子通道更新吊灯止损、执行止损平仓、杠杆漂移钳位与唐奇安突破开仓
    for sname, dc_len in cfg.sleeves:
        pos_map = sleeves[sname]

        for sym in list(pos_map.keys()):
            sp = pos_map[sym]
            ind = indicators.get(sym)
            if ind is None:
                continue
            if sp.qty > 0:
                sp.extreme_px = max(sp.extreme_px, ind.high)
                sp.stop_px = max(sp.stop_px, sp.extreme_px - cfg.atr_stop_mult * ind.atr)
                if ind.close <= sp.stop_px:
                    events.append(f"{sname} STOP_LONG {sym} close={ind.close:.4f} <= stop={sp.stop_px:.4f}")
                    del pos_map[sym]
            else:
                sp.extreme_px = min(sp.extreme_px, ind.low)
                sp.stop_px = min(sp.stop_px, sp.extreme_px + cfg.atr_stop_mult * ind.atr)
                if ind.close >= sp.stop_px:
                    events.append(f"{sname} STOP_SHORT {sym} close={ind.close:.4f} >= stop={sp.stop_px:.4f}")
                    del pos_map[sym]

        rem_gross = sum(
            abs(sp.qty) * indicators[sym].close
            for sym, sp in pos_map.items()
            if sym in indicators
        )
        drift_cap = sub_eq * cfg.max_drift_lev * risk_scale
        target_cap = sub_eq * cfg.max_leverage * risk_scale
        if rem_gross > drift_cap and rem_gross > 1e-6:
            shrink = target_cap / rem_gross
            for sp in pos_map.values():
                sp.qty *= shrink
            events.append(f"{sname} DRIFT_CLAMP {rem_gross/max(sub_eq,1e-6):.2f}x -> {cfg.max_leverage*risk_scale:.2f}x")
            rem_gross = target_cap

        proj_open = len(pos_map)
        proj_alt_open = sum(1 for sym in pos_map if sym.upper() not in MAJORS)
        proj_gross = rem_gross
        proj_alt_gross = sum(
            abs(sp.qty) * indicators[sym].close
            for sym, sp in pos_map.items()
            if sym in indicators and sym.upper() not in MAJORS
        )
        alt_cap_usd = sub_eq * cfg.max_alt_gross_lev * risk_scale

        for spec in universe_ranked:
            sym = spec.symbol
            if proj_open >= cfg.max_positions or proj_gross >= target_cap - cfg.min_order_usd:
                break
            if sym in pos_map or sym not in active_syms:
                continue
            ind = indicators.get(sym)
            if ind is None:
                continue

            is_maj = sym.upper() in MAJORS
            if not is_maj:
                if proj_alt_open >= cfg.max_alt_positions or proj_alt_gross >= alt_cap_usd - cfg.min_order_usd:
                    continue

            hi_prev = ind.dc_hi[dc_len]
            lo_prev = ind.dc_lo[dc_len]
            side = 0.0
            dir_scale = 1.0
            if ind.close > hi_prev:
                side = 1.0
            elif ind.close < lo_prev:
                dir_scale = 1.0 if is_maj else cfg.alt_short_scale
                if dir_scale <= 0.0:
                    continue
                fr_4h, fr_24h = funding_means.get(sym, (0.0, 0.0))
                if fr_24h < cfg.short_fr_block_24h or fr_4h < cfg.short_fr_block_4h:
                    events.append(f"{sname} BLOCK_SHORT_FR {sym} fr4h={fr_4h:.6f} fr24h={fr_24h:.6f}")
                    continue
                side = -1.0

            if side == 0.0:
                continue

            stop_dist = cfg.atr_stop_mult * ind.atr
            r_eff = cfg.major_risk_per_trade * (1.0 if is_maj else cfg.alt_risk_mult)
            single_pct = cfg.major_max_single_pct if is_maj else cfg.alt_max_single_pct

            risk_usd = sub_eq * r_eff * risk_scale * dir_scale
            raw_notional = risk_usd * (ind.close / stop_dist)
            single_cap = sub_eq * single_pct * risk_scale * dir_scale
            avail_total = max(0.0, target_cap - proj_gross)
            if is_maj:
                final_notional = min(raw_notional, single_cap, avail_total)
            else:
                avail_alt = max(0.0, alt_cap_usd - proj_alt_gross)
                final_notional = min(raw_notional, single_cap, avail_total, avail_alt)

            if final_notional < cfg.min_order_usd:
                continue

            tgt_qty = side * (final_notional / ind.close)
            init_stop = ind.close - side * stop_dist
            pos_map[sym] = SleevePos(
                sleeve=sname,
                symbol=sym,
                qty=tgt_qty,
                entry_px=ind.close,
                extreme_px=ind.close,
                stop_px=init_stop,
                opened_ts_ms=bar_ts_ms,
            )
            proj_open += 1
            proj_gross += final_notional
            if not is_maj:
                proj_alt_open += 1
                proj_alt_gross += final_notional
            events.append(
                f"{sname} OPEN_{'LONG' if side > 0 else 'SHORT'} {sym} "
                f"notional=${final_notional:.1f} px={ind.close:.4f} stop={init_stop:.4f}"
            )

    net_targets: dict[str, float] = {}
    for pos_map in sleeves.values():
        for sym, sp in pos_map.items():
            net_targets[sym] = net_targets.get(sym, 0.0) + sp.qty
    net_targets = {sym: q for sym, q in net_targets.items() if abs(q) > 1e-12}

    gross_est = sum(
        abs(q) * indicators[sym].close
        for sym, q in net_targets.items()
        if sym in indicators
    )
    gross_lev_est = gross_est / total_equity if total_equity > 1e-6 else 0.0

    return StrategyDecision(
        new_sleeves=sleeves,
        net_targets=net_targets,
        hwm=hwm,
        dd_pct=dd * 100.0,
        cb_state=cb_state,
        gross_lev_est=gross_lev_est,
        events=events,
    )
