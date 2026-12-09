from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

MAJORS: frozenset[str] = frozenset({"BTC", "ETH", "SOL"})
LIGHTER_CORE: frozenset[str] = frozenset({
    "BTC", "ETH", "SOL", "BNB", "XRP", "NEAR", "ZEC", "ENA", "HYPE", "VVV",
})
EXCLUDED_SYMS: frozenset[str] = frozenset({
    "USDT", "USDC", "BUSD", "TUSD", "FDUSD", "USDE", "DAI", "USTC", "PYUSD",
    "BTCDOM", "DEFI", "BLUEBIRD", "FOOTBALL",
    "XAU", "XAG", "PAXG", "XPT", "XPD", "WTI", "BRENTOIL", "NATGAS",
    "EUR", "GBP", "AUD", "JPY", "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "US10Y",
    "US500", "US100", "SPY", "QQQ", "IWM", "TQQQ", "SQQQ", "SOXL", "SOXS", "KORU", "EWY",
    "AAPL", "AMD", "AMZN", "ARM", "ASML", "AVGO", "COIN", "CRCL", "GOOGL", "HOOD",
    "IBM", "INTC", "META", "MSFT", "MSTR", "MU", "NFLX", "NVDA", "ORCL", "PLTR",
    "QCOM", "TSLA", "TSM", "GME", "BABA", "TENCENT", "XIAOMI",
})
BARS_PER_YEAR_4H: float = 365.0 * 6.0


@dataclass(frozen=True)
class V12Config:
    initial_capital: float = 2500.0
    dc_len: int = 60
    atr_len: int = 20
    atr_stop_mult: float = 3.0
    risk_per_trade: float = 0.015
    max_single_notional_pct: float = 0.35
    alt_risk_mult: float = 0.40
    alt_max_single_pct: float = 0.20
    max_alt_positions: int = 4
    max_alt_gross_lev: float = 0.65
    max_leverage: float = 1.80
    max_drift_lev: float = 2.00
    max_positions: int = 8
    min_listing_bars: int = 360
    alt_short_scale: float = 0.0
    short_fr_block_24h: float = -0.00015
    short_fr_block_4h: float = -0.00025
    use_measured_slip: bool = False
    slip_mult: float = 2.0
    min_slip_bps: float = 2.0
    major_cost_bps: float = 2.0
    alt_cost_bps: float = 5.0
    min_order_usd: float = 15.0
    delist_miss_bars: int = 18
    delist_penalty_bps: float = 100.0
    top_k_pool: int = 15
    allowed_syms: frozenset[str] | None = None
    disable_cb: bool = False
    dd_half_trigger: float = 0.35
    dd_half_recover: float = 0.20
    dd_halt_trigger: float = 0.45


@dataclass
class MarketPanel:
    timestamps: list
    symbols: list[str]
    is_major: np.ndarray
    base_slip_bps: np.ndarray
    open_px: np.ndarray
    high_px: np.ndarray
    low_px: np.ndarray
    close_px: np.ndarray
    close_ffill: np.ndarray
    valid_bar: np.ndarray
    bars_seen: np.ndarray
    adv_30d: np.ndarray
    funding_4h_sum: np.ndarray
    fr_4h_mean: np.ndarray
    fr_24h_mean: np.ndarray
    atr_cache: dict[int, np.ndarray]
    dc_cache: dict[int, tuple[np.ndarray, np.ndarray]]
    rank_cache: dict[tuple[int, frozenset[str] | None], list[np.ndarray]]


def strip_sym(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_4h"):
        stem = stem[:-3]
    if stem.endswith("USDT") and len(stem) > 4:
        stem = stem[:-4]
    return stem.upper()


def safe_filename(symbol: str) -> str:
    return symbol.replace("/", "_").replace(":", "_").strip()


def norm_ts(df: pl.DataFrame, col: str = "timestamp") -> pl.DataFrame:
    dt = df.schema[col]
    if isinstance(dt, pl.Datetime):
        expr = pl.col(col).dt.cast_time_unit("ms")
        expr = expr.dt.convert_time_zone("UTC") if dt.time_zone else expr.dt.replace_time_zone("UTC")
    else:
        mx = int(df[col].max() or 0)
        unit = "us" if mx > 10**14 else ("ms" if mx > 10**11 else "s")
        expr = pl.from_epoch(pl.col(col), time_unit=unit).dt.cast_time_unit("ms").dt.replace_time_zone("UTC")
    return df.with_columns(expr.alias(col))


def load_binance_streaming(data_dir: Path, prefilter_top: int = 30) -> MarketPanel:
    candle_files = sorted(data_dir.glob("*_4h.parquet")) or sorted(p for p in data_dir.glob("*.parquet") if not p.stem.endswith("_funding"))
    file_map: dict[str, Path] = {}
    daily_chunks: list[pl.DataFrame] = []
    for fp in candle_files:
        sym = strip_sym(fp)
        if not sym or "_" in sym or sym in EXCLUDED_SYMS:
            continue
        file_map[sym] = fp
        lf = pl.scan_parquet(fp)
        cols = lf.collect_schema().names()
        df = lf.select(["timestamp", "quote_volume"] if "quote_volume" in cols else ["timestamp", "close", "volume"]).collect()
        if df.height < 360:
            continue
        df = norm_ts(df, "timestamp").sort("timestamp").unique(subset=["timestamp"], keep="last")
        if "quote_volume" not in df.columns:
            df = df.with_columns((pl.col("close") * pl.col("volume")).alias("quote_volume"))
        d_snap = (
            df.with_columns(pl.int_range(1, pl.len() + 1).alias("n_seen"), (pl.col("quote_volume").rolling_mean(window_size=180, min_samples=30) * 6.0).cast(pl.Float32).alias("adv30"))
            .filter((pl.col("n_seen") >= 360) & (pl.col("timestamp").dt.hour() == 0))
            .select([pl.col("timestamp").alias("day"), pl.lit(sym).alias("symbol"), pl.col("adv30")])
        )
        if d_snap.height > 0:
            daily_chunks.append(d_snap)

    ever_top = set(
        pl.concat(daily_chunks)
        .with_columns(pl.col("adv30").rank(method="ordinal", descending=True).over("day").alias("rk"))
        .filter(pl.col("rk") <= prefilter_top)["symbol"].unique().to_list()
    )
    selected_syms = sorted((ever_top | (LIGHTER_CORE & set(file_map.keys()))) & set(file_map.keys()))

    per_sym: dict[str, pl.DataFrame] = {}
    ts_parts: list[pl.Series] = []
    for sym in selected_syms:
        c_df = pl.read_parquet(file_map[sym]).pipe(norm_ts, "timestamp").sort("timestamp").unique(subset=["timestamp"], keep="last", maintain_order=True)
        if "quote_volume" not in c_df.columns:
            c_df = c_df.with_columns((pl.col("close") * pl.col("volume")).alias("quote_volume"))
        f_path = next((p for p in (data_dir / f"{sym}_funding.parquet", data_dir / f"{sym}USDT_funding.parquet") if p.exists()), None)
        if f_path is not None:
            f_raw = pl.read_parquet(f_path).pipe(norm_ts, "timestamp").sort("timestamp").unique(subset=["timestamp"], keep="last", maintain_order=True)
            settle_col = "funding_settlement" if "funding_settlement" in f_raw.columns else "funding_rate"
            rate_col = "funding_rate" if "funding_rate" in f_raw.columns else settle_col
            f_agg = (
                f_raw.with_columns((pl.col("timestamp") - pl.duration(seconds=1)).dt.truncate("4h").alias("bucket_4h"))
                .group_by("bucket_4h")
                .agg(pl.col(settle_col).cast(pl.Float64).sum().alias("funding_4h_sum"), pl.col(rate_col).cast(pl.Float64).mean().alias("fr_4h_mean"))
                .rename({"bucket_4h": "timestamp"})
            )
            m_df = c_df.join(f_agg, on="timestamp", how="left")
        else:
            m_df = c_df.with_columns(pl.lit(0.0).alias("funding_4h_sum"), pl.lit(0.0).alias("fr_4h_mean"))
        m_df = (
            m_df.with_columns(
                pl.col("funding_4h_sum").fill_null(0.0), pl.col("fr_4h_mean").fill_null(0.0),
                pl.lit(True).alias("valid_bar"), pl.int_range(1, pl.len() + 1, dtype=pl.Int32).alias("bars_seen"),
                (pl.col("quote_volume").rolling_mean(window_size=180, min_samples=30) * 6.0).fill_null(0.0).cast(pl.Float32).alias("adv_30d"),
            )
            .with_columns((pl.col("funding_4h_sum").rolling_sum(window_size=6, min_samples=1) / 24.0).alias("fr_24h_mean"))
            .select(["timestamp", "open", "high", "low", "close", "valid_bar", "bars_seen", "adv_30d", "funding_4h_sum", "fr_4h_mean", "fr_24h_mean"])
        )
        per_sym[sym] = m_df
        ts_parts.append(m_df["timestamp"])
    return _assemble_panel(selected_syms, per_sym, ts_parts, np.full(len(selected_syms), 5.0))


def load_lighter_native(lighter_dir: Path) -> MarketPanel | None:
    if not (lighter_dir / "data_audit.parquet").exists() or not (lighter_dir / "universe.parquet").exists():
        return None
    audit_df = pl.read_parquet(lighter_dir / "data_audit.parquet").filter(pl.col("cta_ready")).sort("vol24h_M", descending=True)
    uni_df = pl.read_parquet(lighter_dir / "universe.parquet")
    slip_map = {r["symbol"]: float(r["max_1k_slip_bps"] or 5.0) for r in uni_df.select(["symbol", "max_1k_slip_bps"]).to_dicts()}
    symbols = audit_df["symbol"].to_list()
    vol_map = dict(zip(symbols, audit_df["vol24h_M"].to_list()))
    per_sym: dict[str, pl.DataFrame] = {}
    ts_parts: list[pl.Series] = []
    for sym in symbols:
        fname = safe_filename(sym)
        c_df = pl.read_parquet(lighter_dir / "candles_4h" / f"{fname}.parquet").pipe(norm_ts, "timestamp").sort("timestamp").unique(subset=["timestamp"], keep="last", maintain_order=True)
        f_df = (
            pl.read_parquet(lighter_dir / "fundings_1h" / f"{fname}.parquet").pipe(norm_ts, "timestamp").sort("timestamp").unique(subset=["timestamp"], keep="last", maintain_order=True)
            .with_columns(pl.col("timestamp").dt.truncate("4h").alias("bucket_4h"))
            .group_by("bucket_4h")
            .agg(pl.col("funding_rate").cast(pl.Float64).sum().alias("funding_4h_sum"), pl.col("funding_rate").cast(pl.Float64).mean().alias("fr_4h_mean"))
            .rename({"bucket_4h": "timestamp"})
        )
        m_df = (
            c_df.join(f_df, on="timestamp", how="left")
            .with_columns(pl.col("funding_4h_sum").fill_null(0.0), pl.col("fr_4h_mean").fill_null(0.0), pl.lit(True).alias("valid_bar"), pl.int_range(1, pl.len() + 1, dtype=pl.Int32).alias("bars_seen"), pl.lit(float(vol_map[sym])).cast(pl.Float32).alias("adv_30d"))
            .with_columns((pl.col("funding_4h_sum").rolling_sum(window_size=6, min_samples=1) / 24.0).alias("fr_24h_mean"))
            .select(["timestamp", "open", "high", "low", "close", "valid_bar", "bars_seen", "adv_30d", "funding_4h_sum", "fr_4h_mean", "fr_24h_mean"])
        )
        per_sym[sym] = m_df
        ts_parts.append(m_df["timestamp"])
    return _assemble_panel(symbols, per_sym, ts_parts, np.array([slip_map.get(s, 5.0) for s in symbols], dtype=np.float64))


def _assemble_panel(symbols: list[str], per_sym: dict[str, pl.DataFrame], ts_parts: list[pl.Series], base_slip_bps: np.ndarray) -> MarketPanel:
    master_ts = pl.DataFrame({"timestamp": pl.concat(ts_parts)}).unique().sort("timestamp")
    T, S = master_ts.height, len(symbols)
    open_px, high_px, low_px, close_px, close_ffill = (np.full((T, S), np.nan) for _ in range(5))
    valid_bar = np.zeros((T, S), dtype=bool)
    bars_seen = np.zeros((T, S), dtype=np.int32)
    adv_30d = np.zeros((T, S), dtype=np.float32)
    funding_4h_sum, fr_4h_mean, fr_24h_mean = (np.zeros((T, S)) for _ in range(3))
    for j, sym in enumerate(symbols):
        al = master_ts.join(per_sym[sym], on="timestamp", how="left").with_columns(
            pl.col("close").forward_fill().alias("close_ffill"), pl.col("valid_bar").fill_null(False),
            pl.col("bars_seen").forward_fill().fill_null(0), pl.col("adv_30d").fill_null(0.0),
            pl.col("funding_4h_sum").fill_null(0.0), pl.col("fr_4h_mean").fill_null(0.0), pl.col("fr_24h_mean").forward_fill().fill_null(0.0),
        )
        open_px[:, j], high_px[:, j], low_px[:, j], close_px[:, j], close_ffill[:, j] = al["open"].to_numpy(), al["high"].to_numpy(), al["low"].to_numpy(), al["close"].to_numpy(), al["close_ffill"].to_numpy()
        valid_bar[:, j], bars_seen[:, j], adv_30d[:, j] = al["valid_bar"].to_numpy(), al["bars_seen"].to_numpy(), al["adv_30d"].to_numpy()
        funding_4h_sum[:, j], fr_4h_mean[:, j], fr_24h_mean[:, j] = al["funding_4h_sum"].to_numpy(), al["fr_4h_mean"].to_numpy(), al["fr_24h_mean"].to_numpy()
    return MarketPanel(master_ts["timestamp"].to_list(), symbols, np.array([s.upper() in MAJORS for s in symbols], dtype=bool), base_slip_bps, open_px, high_px, low_px, close_px, close_ffill, valid_bar, bars_seen, adv_30d, funding_4h_sum, fr_4h_mean, fr_24h_mean, {}, {}, {})


def get_atr(md: MarketPanel, atr_len: int) -> np.ndarray:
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


def get_donchian(md: MarketPanel, dc_len: int) -> tuple[np.ndarray, np.ndarray]:
    if dc_len in md.dc_cache:
        return md.dc_cache[dc_len]
    T, S = md.close_px.shape
    hi, lo = np.full((T, S), np.nan), np.full((T, S), np.nan)
    for j in range(S):
        idx = np.flatnonzero(md.valid_bar[:, j])
        if idx.size <= dc_len:
            continue
        hi[idx, j] = pl.Series("h", md.high_px[idx, j]).shift(1).rolling_max(window_size=dc_len, min_samples=dc_len).to_numpy()
        lo[idx, j] = pl.Series("l", md.low_px[idx, j]).shift(1).rolling_min(window_size=dc_len, min_samples=dc_len).to_numpy()
    md.dc_cache[dc_len] = (hi, lo)
    return hi, lo


def get_pit_ranked_pools(md: MarketPanel, top_k: int, min_listing_bars: int, allowed_syms: frozenset[str] | None) -> list[np.ndarray]:
    key = (top_k, allowed_syms)
    if key in md.rank_cache:
        return md.rank_cache[key]
    T, S = md.close_px.shape
    allow_mask = np.array([s in allowed_syms for s in md.symbols], dtype=bool) if allowed_syms is not None else np.ones(S, dtype=bool)
    pools: list[np.ndarray] = []
    for i in range(T):
        idxs = np.flatnonzero(md.valid_bar[i] & (md.bars_seen[i] >= min_listing_bars) & allow_mask & (md.adv_30d[i] > 0.0))
        if idxs.size == 0:
            pools.append(idxs)
            continue
        order = idxs[np.argsort(-md.adv_30d[i, idxs])]
        pools.append(order[:top_k] if top_k > 0 else order)
    md.rank_cache[key] = pools
    return pools


def run_single_sleeve(md: MarketPanel, cfg: V12Config, start_idx: int, end_idx: int | None = None) -> dict:
    T, S = md.close_px.shape
    if end_idx is None:
        end_idx = T
    atr = get_atr(md, cfg.atr_len)
    dc_hi, dc_lo = get_donchian(md, cfg.dc_len)
    pools = get_pit_ranked_pools(md, cfg.top_k_pool, cfg.min_listing_bars, cfg.allowed_syms)
    cost_rate = (np.maximum(cfg.min_slip_bps, cfg.slip_mult * md.base_slip_bps) if cfg.use_measured_slip else np.where(md.is_major, cfg.major_cost_bps, cfg.alt_cost_bps)) / 10_000.0
    delist_rate = cfg.delist_penalty_bps / 10_000.0

    realized = cfg.initial_capital
    qty, avg_entry, extreme_px, stop_px = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
    miss_streak = np.zeros(S, dtype=np.int32)
    active_pos: set[int] = set()
    pending: dict[int, tuple[str, float, str]] = {}
    hwm = cfg.initial_capital
    half_active = halted = False
    cb_half_hits = cb_halt_hits = total_trades = 0
    n_steps = end_idx - start_idx
    eq_curve, lev_curve = np.empty(n_steps), np.empty(n_steps)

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
                realized -= abs(dq) * px * cost_rate[j]
                if act == "CLOSE":
                    realized += old_q * (px - avg_entry[j])
                    total_trades += 1
                    qty[j] = avg_entry[j] = extreme_px[j] = stop_px[j] = 0.0
                    miss_streak[j] = 0
                    active_pos.discard(j)
                elif act == "SCALE":
                    realized += (old_q - tgt_q) * (px - avg_entry[j])
                    qty[j] = tgt_q
                elif act == "OPEN":
                    qty[j], avg_entry[j], extreme_px[j] = tgt_q, px, px
                    atr_prev = float(atr[i - 1, j]) if (i > 0 and not np.isnan(atr[i - 1, j])) else 0.0
                    stop_px[j] = px - cfg.atr_stop_mult * atr_prev if tgt_q > 0 else px + cfg.atr_stop_mult * atr_prev
                    miss_streak[j] = 0
                    active_pos.add(j)
            pending = next_p

        unrealized = gross_notional = 0.0
        to_delist: list[int] = []
        for j in list(active_pos):
            q, c_px = qty[j], float(md.close_ffill[i, j])
            if np.isnan(c_px) or c_px <= 0:
                continue
            if md.valid_bar[i, j]:
                miss_streak[j] = 0
            else:
                miss_streak[j] += 1
                if miss_streak[j] >= cfg.delist_miss_bars:
                    to_delist.append(j)
                    continue
            f_sum = float(md.funding_4h_sum[i, j])
            if f_sum != 0.0:
                o_px = float(md.open_px[i, j]) if md.valid_bar[i, j] else c_px
                realized += -q * (0.5 * (o_px + c_px)) * f_sum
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

        for j in to_delist:
            q, c_px = qty[j], float(md.close_ffill[i, j])
            realized += q * (c_px - avg_entry[j]) - abs(q) * c_px * delist_rate
            total_trades += 1
            qty[j] = avg_entry[j] = 0.0
            miss_streak[j] = 0
            active_pos.discard(j)
            pending.pop(j, None)

        equity = max(0.0, realized + unrealized)
        eq_curve[step_k], lev_curve[step_k] = equity, (gross_notional / equity if equity > 1e-6 else 0.0)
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
                for j in active_pos:
                    pending[j] = ("CLOSE", 0.0, "CB_HALT")
                continue
            if not halted:
                if not half_active and dd >= cfg.dd_half_trigger:
                    half_active = True
                    cb_half_hits += 1
                    for j in active_pos:
                        pending[j] = ("SCALE", qty[j] * 0.5, "CB_HALF")
                elif half_active and dd <= cfg.dd_half_recover:
                    half_active = False
        if halted:
            continue
        risk_scale = 0.5 if half_active else 1.0

        closing_set: set[int] = set()
        for j in active_pos:
            if md.valid_bar[i, j]:
                c_px = float(md.close_px[i, j])
                if (qty[j] > 0 and c_px <= stop_px[j]) or (qty[j] < 0 and c_px >= stop_px[j]):
                    pending[j] = ("CLOSE", 0.0, "CHANDELIER_SL")
                    closing_set.add(j)

        rem_gross = sum(abs(qty[j]) * float(md.close_ffill[i, j]) for j in active_pos if j not in closing_set)
        rem_alt_gross = sum(abs(qty[j]) * float(md.close_ffill[i, j]) for j in active_pos if (j not in closing_set and not md.is_major[j]))
        drift_cap, target_cap = equity * cfg.max_drift_lev * risk_scale, equity * cfg.max_leverage * risk_scale
        if rem_gross > drift_cap and rem_gross > 1e-6:
            shrink = target_cap / rem_gross
            for j in active_pos:
                if j not in closing_set and j not in pending:
                    pending[j] = ("SCALE", qty[j] * shrink, "DRIFT_CLAMP")
            rem_gross, rem_alt_gross = target_cap, rem_alt_gross * shrink

        proj_open = len(active_pos) - len(closing_set)
        proj_alt_open = sum(1 for j in active_pos if (j not in closing_set and not md.is_major[j]))
        proj_gross, proj_alt_gross = rem_gross, rem_alt_gross
        alt_cap_usd = equity * cfg.max_alt_gross_lev * risk_scale

        for j in pools[i]:
            if proj_open >= cfg.max_positions or proj_gross >= target_cap - cfg.min_order_usd:
                break
            if j in active_pos or j in pending:
                continue
            is_maj = bool(md.is_major[j])
            if not is_maj and (proj_alt_open >= cfg.max_alt_positions or proj_alt_gross >= alt_cap_usd - cfg.min_order_usd):
                continue
            c_px, a_i, hi_p, lo_p = float(md.close_px[i, j]), float(atr[i, j]), float(dc_hi[i, j]), float(dc_lo[i, j])
            if np.isnan(a_i) or a_i <= 0 or np.isnan(hi_p) or np.isnan(lo_p):
                continue
            side, dir_scale = 0.0, 1.0
            if c_px > hi_p:
                side = 1.0
            elif c_px < lo_p:
                dir_scale = 1.0 if is_maj else cfg.alt_short_scale
                if dir_scale <= 0.0 or float(md.fr_24h_mean[i, j]) < cfg.short_fr_block_24h or float(md.fr_4h_mean[i, j]) < cfg.short_fr_block_4h:
                    continue
                side = -1.0
            if side == 0.0:
                continue
            r_eff = cfg.risk_per_trade * (1.0 if is_maj else cfg.alt_risk_mult)
            single_pct = cfg.max_single_notional_pct if is_maj else cfg.alt_max_single_pct
            raw_n = equity * r_eff * risk_scale * dir_scale * (c_px / (cfg.atr_stop_mult * a_i))
            single_cap = equity * single_pct * risk_scale * dir_scale
            avail = max(0.0, target_cap - proj_gross)
            final_n = min(raw_n, single_cap, avail) if is_maj else min(raw_n, single_cap, avail, max(0.0, alt_cap_usd - proj_alt_gross))
            if final_n < cfg.min_order_usd:
                continue
            pending[j] = ("OPEN", side * (final_n / c_px), "OPEN")
            proj_open += 1
            proj_gross += final_n
            if not is_maj:
                proj_alt_open += 1
                proj_alt_gross += final_n

    return {"eq": eq_curve, "lev": lev_curve, "trades": total_trades, "cb_hits": (cb_half_hits, cb_halt_hits)}


def eval_curve(eq: np.ndarray, init_cap: float) -> dict:
    rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9) if eq.size > 1 else np.zeros(1)
    tot = eq[-1] / init_cap - 1.0
    yrs = max(eq.size / BARS_PER_YEAR_4H, 1e-6)
    cagr = (eq[-1] / init_cap) ** (1.0 / yrs) - 1.0 if eq[-1] > 0 else -1.0
    sd = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
    sr = float(np.mean(rets)) / sd * math.sqrt(BARS_PER_YEAR_4H) if sd > 1e-12 else 0.0
    mdd = float(np.max(1.0 - eq / np.maximum(np.maximum.accumulate(eq), 1e-9)))
    return {"tot_ret%": round(tot * 100.0, 2), "cagr%": round(cagr * 100.0, 2), "sharpe": round(sr, 2), "max_dd%": round(mdd * 100.0, 2)}


def run_blend(md: MarketPanel, base_cfg: V12Config, start_idx: int, end_idx: int | None = None) -> dict:
    sub_cap = base_cfg.initial_capital * 0.5
    r60 = run_single_sleeve(md, replace(base_cfg, initial_capital=sub_cap, dc_len=60), start_idx, end_idx)
    r100 = run_single_sleeve(md, replace(base_cfg, initial_capital=sub_cap, dc_len=100), start_idx, end_idx)
    eq = r60["eq"] + r100["eq"]
    return {**eval_curve(eq, base_cfg.initial_capital), "trades": r60["trades"] + r100["trades"], "cb": f"{r60['cb_hits'][0]+r100['cb_hits'][0]}/{r60['cb_hits'][1]+r100['cb_hits'][1]}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="CTA V1.2-B 双所复核入口")
    parser.add_argument("--data-dir", type=Path, default=Path("/root/data/binance_um_2023_2026"))
    parser.add_argument("--lighter-dir", type=Path, default=Path("data"))
    parser.add_argument("--capital", type=float, default=2500.0)
    args = parser.parse_args()
    md_bn = load_binance_streaming(args.data_dir)
    start_bn = int(np.flatnonzero(md_bn.bars_seen[:, md_bn.symbols.index("BTC")] >= 360)[0])
    v12_b = V12Config(initial_capital=args.capital)
    print("Binance 4Y PIT Top-15 V1.2-B:", run_blend(md_bn, v12_b, start_bn))
    md_lt = load_lighter_native(args.lighter_dir)
    if md_lt is not None:
        start_lt = int(np.flatnonzero(np.any(md_lt.bars_seen >= 360, axis=1))[0])
        print("Lighter Native 11-Coin V1.2-B:", run_blend(md_lt, replace(v12_b, use_measured_slip=True, top_k_pool=0), start_lt))


if __name__ == "__main__":
    main()
