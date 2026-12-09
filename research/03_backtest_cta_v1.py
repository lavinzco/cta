from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

DATA_DIR = Path("data")
CANDLES_DIR = DATA_DIR / "candles_4h"
FUNDINGS_DIR = DATA_DIR / "fundings_1h"

MAJORS: frozenset[str] = frozenset({"BTC", "ETH", "SOL"})
BARS_PER_YEAR_4H: float = 365.0 * 6.0


@dataclass(frozen=True)
class CTAConfig:
    initial_capital: float = 2500.0
    dc_len: int = 60
    atr_len: int = 20
    atr_stop_mult: float = 3.0
    risk_per_trade: float = 0.02
    max_single_notional_pct: float = 0.35
    max_leverage: float = 1.80
    max_positions: int = 8
    min_listing_bars: int = 360
    alt_short_scale: float = 0.5
    short_fr_block_24h: float = -0.00015
    short_fr_block_4h: float = -0.00025
    short_fr_exit_4h: float = -0.00050
    slip_mult: float = 2.0
    min_slip_bps: float = 2.0
    min_order_usd: float = 15.0
    disable_cb: bool = False
    dd_half_trigger: float = 0.35
    dd_half_recover: float = 0.20
    dd_halt_trigger: float = 0.45


@dataclass
class MarketData:
    timestamps: list
    symbols: list[str]
    is_major: np.ndarray
    vol_rank: np.ndarray
    base_slip_bps: np.ndarray
    open_px: np.ndarray
    high_px: np.ndarray
    low_px: np.ndarray
    close_px: np.ndarray
    close_ffill: np.ndarray
    valid_bar: np.ndarray
    bars_seen: np.ndarray
    funding_4h_sum: np.ndarray
    fr_4h_mean: np.ndarray
    fr_24h_mean: np.ndarray
    atr_cache: dict[int, np.ndarray]
    dc_cache: dict[int, tuple[np.ndarray, np.ndarray]]


def safe_filename(symbol: str) -> str:
    return symbol.replace("/", "_").replace(":", "_").strip()


def load_market_data() -> MarketData:
    audit_df = pl.read_parquet(DATA_DIR / "data_audit.parquet").filter(pl.col("cta_ready")).sort("vol24h_M", descending=True)
    uni_df = pl.read_parquet(DATA_DIR / "universe.parquet")
    slip_map = {r["symbol"]: float(r["max_1k_slip_bps"] or 5.0) for r in uni_df.select(["symbol", "max_1k_slip_bps"]).to_dicts()}
    symbols = audit_df["symbol"].to_list()
    vol_rank = np.array(audit_df["vol24h_M"].to_list(), dtype=np.float64)
    is_major = np.array([s.upper() in MAJORS for s in symbols], dtype=bool)
    base_slip_bps = np.array([slip_map.get(s, 5.0) for s in symbols], dtype=np.float64)

    per_sym_dfs: dict[str, pl.DataFrame] = {}
    all_ts_list: list[pl.Series] = []
    for sym in symbols:
        fname = safe_filename(sym)
        c_df = pl.read_parquet(CANDLES_DIR / f"{fname}.parquet").with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC"))).sort("timestamp").unique(subset=["timestamp"], keep="last", maintain_order=True)
        f_df = (
            pl.read_parquet(FUNDINGS_DIR / f"{fname}.parquet")
            .with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
            .sort("timestamp").unique(subset=["timestamp"], keep="last", maintain_order=True)
            .with_columns(pl.col("timestamp").dt.truncate("4h").alias("bucket_4h"))
            .group_by("bucket_4h")
            .agg(pl.col("funding_rate").sum().alias("funding_4h_sum"), pl.col("funding_rate").mean().alias("fr_4h_mean"))
            .rename({"bucket_4h": "timestamp"})
        )
        merged = (
            c_df.join(f_df, on="timestamp", how="left")
            .with_columns(pl.col("funding_4h_sum").fill_null(0.0), pl.col("fr_4h_mean").fill_null(0.0), pl.lit(True).alias("valid_bar"), pl.int_range(1, pl.len() + 1, dtype=pl.Int32).alias("bars_seen"))
            .with_columns((pl.col("funding_4h_sum").rolling_sum(window_size=6, min_samples=1) / 24.0).alias("fr_24h_mean"))
        )
        per_sym_dfs[sym] = merged
        all_ts_list.append(merged["timestamp"])

    master_ts = pl.DataFrame({"timestamp": pl.concat(all_ts_list)}).unique().sort("timestamp")
    T, S = master_ts.height, len(symbols)
    open_px = np.full((T, S), np.nan)
    high_px = np.full((T, S), np.nan)
    low_px = np.full((T, S), np.nan)
    close_px = np.full((T, S), np.nan)
    close_ffill = np.full((T, S), np.nan)
    valid_bar = np.zeros((T, S), dtype=bool)
    bars_seen = np.zeros((T, S), dtype=np.int32)
    funding_4h_sum = np.zeros((T, S))
    fr_4h_mean = np.zeros((T, S))
    fr_24h_mean = np.zeros((T, S))

    for j, sym in enumerate(symbols):
        al = master_ts.join(per_sym_dfs[sym], on="timestamp", how="left").with_columns(
            pl.col("close").forward_fill().alias("close_ffill"), pl.col("valid_bar").fill_null(False),
            pl.col("bars_seen").forward_fill().fill_null(0), pl.col("funding_4h_sum").fill_null(0.0),
            pl.col("fr_4h_mean").fill_null(0.0), pl.col("fr_24h_mean").forward_fill().fill_null(0.0),
        )
        open_px[:, j], high_px[:, j], low_px[:, j], close_px[:, j] = al["open"].to_numpy(), al["high"].to_numpy(), al["low"].to_numpy(), al["close"].to_numpy()
        close_ffill[:, j], valid_bar[:, j], bars_seen[:, j] = al["close_ffill"].to_numpy(), al["valid_bar"].to_numpy(), al["bars_seen"].to_numpy()
        funding_4h_sum[:, j], fr_4h_mean[:, j], fr_24h_mean[:, j] = al["funding_4h_sum"].to_numpy(), al["fr_4h_mean"].to_numpy(), al["fr_24h_mean"].to_numpy()

    return MarketData(master_ts["timestamp"].to_list(), symbols, is_major, vol_rank, base_slip_bps, open_px, high_px, low_px, close_px, close_ffill, valid_bar, bars_seen, funding_4h_sum, fr_4h_mean, fr_24h_mean, {}, {})


def get_atr(md: MarketData, atr_len: int) -> np.ndarray:
    if atr_len in md.atr_cache:
        return md.atr_cache[atr_len]
    T, S = md.close_px.shape
    out = np.full((T, S), np.nan)
    for j in range(S):
        idx = np.flatnonzero(md.valid_bar[:, j])
        if idx.size <= atr_len:
            continue
        h, l, c = md.high_px[idx, j], md.low_px[idx, j], md.close_px[idx, j]
        tr = np.empty_like(c)
        tr[0] = h[0] - l[0]
        tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        cs = np.cumsum(np.insert(tr, 0, 0.0))
        a = np.full_like(c, np.nan)
        a[atr_len - 1 :] = (cs[atr_len:] - cs[:-atr_len]) / atr_len
        out[idx, j] = a
    md.atr_cache[atr_len] = out
    return out


def get_donchian(md: MarketData, dc_len: int) -> tuple[np.ndarray, np.ndarray]:
    if dc_len in md.dc_cache:
        return md.dc_cache[dc_len]
    T, S = md.close_px.shape
    dc_hi, dc_lo = np.full((T, S), np.nan), np.full((T, S), np.nan)
    for j in range(S):
        idx = np.flatnonzero(md.valid_bar[:, j])
        if idx.size <= dc_len:
            continue
        dc_hi[idx, j] = pl.Series("h", md.high_px[idx, j]).shift(1).rolling_max(window_size=dc_len, min_samples=dc_len).to_numpy()
        dc_lo[idx, j] = pl.Series("l", md.low_px[idx, j]).shift(1).rolling_min(window_size=dc_len, min_samples=dc_len).to_numpy()
    md.dc_cache[dc_len] = (dc_hi, dc_lo)
    return dc_hi, dc_lo


def run_backtest(md: MarketData, cfg: CTAConfig, start_idx: int | None = None, end_idx: int | None = None, record_details: bool = False) -> dict:
    T, S = md.close_px.shape
    atr = get_atr(md, cfg.atr_len)
    dc_hi, dc_lo = get_donchian(md, cfg.dc_len)
    if start_idx is None:
        start_idx = int(np.flatnonzero(np.any(md.bars_seen >= cfg.min_listing_bars, axis=1))[0])
    if end_idx is None:
        end_idx = T

    slip_rate = np.maximum(cfg.min_slip_bps, cfg.slip_mult * md.base_slip_bps) / 10_000.0
    sym_order = np.argsort(-md.vol_rank)
    realized = cfg.initial_capital
    qty, avg_entry, extreme_px, stop_px = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
    entry_bar = np.full(S, -1, dtype=np.int32)
    trade_funding, trade_slip = np.zeros(S), np.zeros(S)
    pending: dict[int, tuple[str, float, str]] = {}

    hwm = cfg.initial_capital
    half_active = halted = False
    cb_half_hits = cb_halt_hits = blocked_short_fr = forced_exit_short_fr = 0
    long_px_pnl = short_px_pnl = long_fund_pnl = short_fund_pnl = total_slip_usd = total_turnover_usd = 0.0
    sym_px_pnl, sym_fund_pnl, sym_slip_usd = np.zeros(S), np.zeros(S), np.zeros(S)
    sym_trades = np.zeros(S, dtype=np.int32)

    n_steps = end_idx - start_idx
    eq_curve, lev_curve, pos_curve = np.empty(n_steps), np.empty(n_steps), np.empty(n_steps, dtype=np.int32)
    trades_log: list[dict] = []

    for step_k, i in enumerate(range(start_idx, end_idx)):
        if pending:
            next_p: dict[int, tuple[str, float, str]] = {}
            for j, (act, tgt_q, reason) in pending.items():
                if not md.valid_bar[i, j] or np.isnan(md.open_px[i, j]):
                    if act in ("CLOSE", "SCALE"):
                        next_p[j] = (act, tgt_q, reason)
                    continue
                px, old_q = float(md.open_px[i, j]), qty[j]
                dq = tgt_q - old_q
                if abs(dq) < 1e-12:
                    continue
                notional_tr = abs(dq) * px
                slip_cost = notional_tr * slip_rate[j]
                realized -= slip_cost
                total_slip_usd += slip_cost
                total_turnover_usd += notional_tr
                sym_slip_usd[j] += slip_cost
                if act == "CLOSE":
                    pnl = old_q * (px - avg_entry[j])
                    realized += pnl
                    if old_q > 0:
                        long_px_pnl += pnl
                    else:
                        short_px_pnl += pnl
                    sym_px_pnl[j] += pnl
                    sym_trades[j] += 1
                    trades_log.append({"symbol": md.symbols[j], "side": "LONG" if old_q > 0 else "SHORT", "hold_bars": int(i - entry_bar[j]), "net_pnl": pnl + trade_funding[j] - (trade_slip[j] + slip_cost), "reason": reason})
                    qty[j] = avg_entry[j] = extreme_px[j] = stop_px[j] = trade_funding[j] = trade_slip[j] = 0.0
                    entry_bar[j] = -1
                elif act == "SCALE":
                    pnl = (old_q - tgt_q) * (px - avg_entry[j])
                    realized += pnl
                    if old_q > 0:
                        long_px_pnl += pnl
                    else:
                        short_px_pnl += pnl
                    sym_px_pnl[j] += pnl
                    trade_slip[j] += slip_cost
                    qty[j] = tgt_q
                elif act == "OPEN":
                    qty[j], avg_entry[j], extreme_px[j] = tgt_q, px, px
                    atr_prev = float(atr[i - 1, j]) if (i > 0 and not np.isnan(atr[i - 1, j])) else 0.0
                    stop_px[j] = px - cfg.atr_stop_mult * atr_prev if tgt_q > 0 else px + cfg.atr_stop_mult * atr_prev
                    entry_bar[j], trade_funding[j], trade_slip[j] = i, 0.0, slip_cost
            pending = next_p

        unrealized = gross_notional = 0.0
        n_open = 0
        for j in range(S):
            q = qty[j]
            if abs(q) < 1e-12:
                continue
            n_open += 1
            c_px = float(md.close_ffill[i, j])
            if np.isnan(c_px) or c_px <= 0:
                continue
            f_sum = float(md.funding_4h_sum[i, j])
            if f_sum != 0.0:
                o_px = float(md.open_px[i, j]) if md.valid_bar[i, j] else c_px
                f_cf = -q * (0.5 * (o_px + c_px)) * f_sum
                realized += f_cf
                trade_funding[j] += f_cf
                sym_fund_pnl[j] += f_cf
                if q > 0:
                    long_fund_pnl += f_cf
                else:
                    short_fund_pnl += f_cf
            if md.valid_bar[i, j] and not np.isnan(atr[i, j]):
                a_i = float(atr[i, j])
                if q > 0:
                    extreme_px[j] = max(extreme_px[j], float(md.high_px[i, j]))
                    stop_px[j] = max(stop_px[j], extreme_px[j] - cfg.atr_stop_mult * a_i)
                else:
                    extreme_px[j] = min(extreme_px[j], float(md.low_px[i, j]))
                    stop_px[j] = min(stop_px[j], extreme_px[j] + cfg.atr_stop_mult * a_i)
            unrealized += q * (c_px - avg_entry[j])
            gross_notional += abs(q) * c_px

        equity = max(0.0, realized + unrealized)
        eq_curve[step_k], lev_curve[step_k], pos_curve[step_k] = equity, (gross_notional / equity if equity > 1e-6 else 0.0), n_open
        if i == end_idx - 1:
            break

        hwm = max(hwm, equity)
        dd = 1.0 - equity / hwm if hwm > 1e-9 else 1.0
        if equity <= 10.0:
            halted = True
        elif not cfg.disable_cb:
            if not halted and dd >= cfg.dd_halt_trigger:
                halted = True
                cb_halt_hits += 1
                for j in range(S):
                    if abs(qty[j]) > 1e-12:
                        pending[j] = ("CLOSE", 0.0, "CB_HALT_45")
                continue
            if not halted:
                if not half_active and dd >= cfg.dd_half_trigger:
                    half_active = True
                    cb_half_hits += 1
                    for j in range(S):
                        if abs(qty[j]) > 1e-12:
                            pending[j] = ("SCALE", qty[j] * 0.5, "CB_HALF_35")
                elif half_active and dd <= cfg.dd_half_recover:
                    half_active = False
        if halted:
            continue
        risk_scale = 0.5 if half_active else 1.0

        closing_set: set[int] = set()
        for j in range(S):
            q = qty[j]
            if abs(q) < 1e-12 or not md.valid_bar[i, j]:
                continue
            c_px = float(md.close_px[i, j])
            if (q > 0 and c_px <= stop_px[j]) or (q < 0 and c_px >= stop_px[j]):
                pending[j] = ("CLOSE", 0.0, "CHANDELIER_SL")
                closing_set.add(j)
            elif q < 0 and (not md.is_major[j]) and float(md.fr_4h_mean[i, j]) < cfg.short_fr_exit_4h:
                pending[j] = ("CLOSE", 0.0, "SHORT_FR_EXIT")
                closing_set.add(j)
                forced_exit_short_fr += 1

        proj_open = n_open - len(closing_set)
        proj_gross = sum(abs(qty[j]) * float(md.close_ffill[i, j]) for j in range(S) if abs(qty[j]) > 1e-12 and j not in closing_set)
        max_gross_usd = equity * cfg.max_leverage * risk_scale

        for j in sym_order:
            if proj_open >= cfg.max_positions or proj_gross >= max_gross_usd - cfg.min_order_usd:
                break
            if abs(qty[j]) > 1e-12 or j in pending or not md.valid_bar[i, j] or md.bars_seen[i, j] < cfg.min_listing_bars:
                continue
            c_px, a_i, hi_p, lo_p = float(md.close_px[i, j]), float(atr[i, j]), float(dc_hi[i, j]), float(dc_lo[i, j])
            if np.isnan(a_i) or a_i <= 0 or np.isnan(hi_p) or np.isnan(lo_p):
                continue
            side, dir_scale = 0.0, 1.0
            if c_px > hi_p:
                side = 1.0
            elif c_px < lo_p:
                dir_scale = 1.0 if md.is_major[j] else cfg.alt_short_scale
                if dir_scale <= 0.0:
                    continue
                if float(md.fr_24h_mean[i, j]) < cfg.short_fr_block_24h or float(md.fr_4h_mean[i, j]) < cfg.short_fr_block_4h:
                    blocked_short_fr += 1
                    continue
                side = -1.0
            if side == 0.0:
                continue
            final_n = min(equity * cfg.risk_per_trade * risk_scale * dir_scale * (c_px / (cfg.atr_stop_mult * a_i)), equity * cfg.max_single_notional_pct * risk_scale * dir_scale, max(0.0, max_gross_usd - proj_gross))
            if final_n < cfg.min_order_usd:
                continue
            pending[j] = ("OPEN", side * (final_n / c_px), "OPEN")
            proj_open += 1
            proj_gross += final_n

    rets = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-9) if n_steps > 1 else np.zeros(1)
    tot_ret = eq_curve[-1] / cfg.initial_capital - 1.0
    years = max(n_steps / BARS_PER_YEAR_4H, 1e-6)
    cagr = (eq_curve[-1] / cfg.initial_capital) ** (1.0 / years) - 1.0 if eq_curve[-1] > 0 else -1.0
    sd = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
    sharpe = (float(np.mean(rets)) / sd * math.sqrt(BARS_PER_YEAR_4H)) if sd > 1e-12 else 0.0
    max_dd = float(np.max(1.0 - eq_curve / np.maximum(np.maximum.accumulate(eq_curve), 1e-9)))
    end_unrl_l = sum(qty[j] * (float(md.close_ffill[end_idx - 1, j]) - avg_entry[j]) for j in range(S) if qty[j] > 1e-12)
    end_unrl_s = sum(qty[j] * (float(md.close_ffill[end_idx - 1, j]) - avg_entry[j]) for j in range(S) if qty[j] < -1e-12)
    return {
        "tot_ret%": round(tot_ret * 100.0, 2), "cagr%": round(cagr * 100.0, 2), "sharpe": round(sharpe, 2),
        "max_dd%": round(max_dd * 100.0, 2), "calmar": round(cagr / max_dd, 2) if max_dd > 1e-6 else 0.0,
        "trades": len(trades_log), "avg_lev": round(float(np.mean(lev_curve)), 2), "max_lev": round(float(np.max(lev_curve)), 2),
        "cb_35_45": f"{cb_half_hits}/{cb_halt_hits}",
        "L_px$": round(long_px_pnl + end_unrl_l, 2), "S_px$": round(short_px_pnl + end_unrl_s, 2),
        "L_fn$": round(long_fund_pnl, 2), "S_fn$": round(short_fund_pnl, 2), "slip$": round(-total_slip_usd, 2),
        "turn_x": round(total_turnover_usd / cfg.initial_capital, 1),
        "eq_curve": eq_curve, "start_idx": start_idx, "end_idx": end_idx,
    }


def calc_btc_benchmark(md: MarketData, start_idx: int, end_idx: int) -> dict:
    px = md.close_ffill[start_idx:end_idx, md.symbols.index("BTC")]
    rets = np.diff(px) / np.maximum(px[:-1], 1e-9)
    tot_ret = px[-1] / px[0] - 1.0
    years = max(len(px) / BARS_PER_YEAR_4H, 1e-6)
    cagr = (px[-1] / px[0]) ** (1.0 / years) - 1.0
    sd = float(np.std(rets, ddof=1))
    mdd = float(np.max(1.0 - px / np.maximum(np.maximum.accumulate(px), 1e-9)))
    return {"name": "BTC Buy&Hold", "tot_ret%": round(tot_ret * 100.0, 2), "cagr%": round(cagr * 100.0, 2), "sharpe": round(float(np.mean(rets)) / sd * math.sqrt(BARS_PER_YEAR_4H), 2), "max_dd%": round(mdd * 100.0, 2)}


if __name__ == "__main__":
    md = load_market_data()
    print({k: v for k, v in run_backtest(md, CTAConfig()).items() if k != "eq_curve"})
