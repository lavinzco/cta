from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from lighter_client import LighterPublicClient, WafBlockedError

DATA_DIR = Path("data")
CANDLES_DIR = DATA_DIR / "candles_4h"
FUNDINGS_DIR = DATA_DIR / "fundings_1h"
CANDLES_DIR.mkdir(parents=True, exist_ok=True)
FUNDINGS_DIR.mkdir(parents=True, exist_ok=True)

STEP_4H_MS = 4 * 3600 * 1000
STEP_1H_MS = 3600 * 1000
MAX_CANDLES_PER_CALL = 500
MAX_FUNDINGS_PER_CALL = 750


def to_float(val: object, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def to_ms(ts: int) -> int:
    return ts * 1000 if ts < 10**11 else ts


def align_floor(ts_ms: int, step_ms: int) -> int:
    return (ts_ms // step_ms) * step_ms


def safe_filename(symbol: str) -> str:
    return symbol.replace("/", "_").replace(":", "_").strip()


def atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def fetch_candles_4h(api: LighterPublicClient, market_id: int, symbol: str, target_start_ms: int, target_end_ms: int) -> pl.DataFrame:
    start_aligned = align_floor(target_start_ms, STEP_4H_MS)
    cursor_end = align_floor(target_end_ms, STEP_4H_MS)
    records: dict[int, dict] = {}
    pages = 0
    while cursor_end > start_aligned:
        cursor_start = max(start_aligned, cursor_end - (MAX_CANDLES_PER_CALL - 1) * STEP_4H_MS)
        if cursor_start >= cursor_end:
            break
        resp = api.get(
            "/api/v1/candles",
            params={"market_id": market_id, "resolution": "4h", "start_timestamp": cursor_start, "end_timestamp": cursor_end, "count_back": MAX_CANDLES_PER_CALL},
        )
        pages += 1
        batch = resp.get("c") or resp.get("candlesticks") or resp.get("candles") or []
        if not batch:
            break
        batch_ts: list[int] = []
        for x in batch:
            raw_t = x.get("t", x.get("timestamp"))
            if raw_t is None:
                continue
            ts_ms = align_floor(to_ms(int(raw_t)), STEP_4H_MS)
            c_px = to_float(x.get("c", x.get("close")))
            base_vol = to_float(x.get("v", x.get("volume", x.get("volume0"))))
            raw_qvol = x.get("V", x.get("quote_volume", x.get("volume1")))
            records[ts_ms] = {
                "ts_ms": ts_ms,
                "open": to_float(x.get("o", x.get("open"))),
                "high": to_float(x.get("h", x.get("high"))),
                "low": to_float(x.get("l", x.get("low"))),
                "close": c_px,
                "volume": base_vol,
                "quote_volume": to_float(raw_qvol) if raw_qvol is not None else (c_px * base_vol),
            }
            batch_ts.append(ts_ms)
        if not batch_ts or min(batch_ts) <= start_aligned or pages >= 60:
            break
        next_end = align_floor(min(batch_ts), STEP_4H_MS) - STEP_4H_MS
        cursor_end = (cursor_start - STEP_4H_MS) if next_end >= cursor_end else next_end

    if not records:
        return pl.DataFrame(schema={"symbol": pl.String, "market_id": pl.Int32, "timestamp": pl.Datetime("ms", "UTC"), "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64, "quote_volume": pl.Float64})
    return (
        pl.DataFrame([records[k] for k in sorted(records.keys())])
        .with_columns(
            pl.lit(symbol).cast(pl.String).alias("symbol"),
            pl.lit(market_id).cast(pl.Int32).alias("market_id"),
            pl.from_epoch(pl.col("ts_ms"), time_unit="ms").dt.replace_time_zone("UTC").alias("timestamp"),
        )
        .select(["symbol", "market_id", "timestamp", "open", "high", "low", "close", "volume", "quote_volume"])
    )


def fetch_fundings_1h(api: LighterPublicClient, market_id: int, symbol: str, target_start_ms: int, target_end_ms: int) -> pl.DataFrame:
    start_aligned = align_floor(target_start_ms, STEP_1H_MS)
    cursor_end = align_floor(target_end_ms, STEP_1H_MS)
    records: dict[int, dict] = {}
    pages = 0
    while cursor_end > start_aligned:
        cursor_start = max(start_aligned, cursor_end - (MAX_FUNDINGS_PER_CALL - 1) * STEP_1H_MS)
        if cursor_start >= cursor_end:
            break
        resp = api.get(
            "/api/v1/fundings",
            params={"market_id": market_id, "resolution": "1h", "start_timestamp": cursor_start, "end_timestamp": cursor_end, "count_back": MAX_FUNDINGS_PER_CALL},
        )
        pages += 1
        batch = resp.get("fundings") or []
        if not batch:
            break
        batch_ts: list[int] = []
        for x in batch:
            raw_t = x.get("timestamp", x.get("t"))
            if raw_t is None:
                continue
            ts_ms = align_floor(to_ms(int(raw_t)), STEP_1H_MS)
            raw_rate_pct = abs(to_float(x.get("rate")))
            direction = str(x.get("direction", "long")).strip().lower()
            sign = -1.0 if direction == "short" else 1.0
            records[ts_ms] = {"ts_ms": ts_ms, "funding_rate": sign * (raw_rate_pct / 100.0), "raw_rate_pct": raw_rate_pct, "direction": direction}
            batch_ts.append(ts_ms)
        if not batch_ts or min(batch_ts) <= start_aligned or pages >= 60:
            break
        next_end = align_floor(min(batch_ts), STEP_1H_MS) - STEP_1H_MS
        cursor_end = (cursor_start - STEP_1H_MS) if next_end >= cursor_end else next_end

    if not records:
        return pl.DataFrame(schema={"symbol": pl.String, "market_id": pl.Int32, "timestamp": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64, "raw_rate_pct": pl.Float64, "direction": pl.String})
    return (
        pl.DataFrame([records[k] for k in sorted(records.keys())])
        .with_columns(
            pl.lit(symbol).cast(pl.String).alias("symbol"),
            pl.lit(market_id).cast(pl.Int32).alias("market_id"),
            pl.from_epoch(pl.col("ts_ms"), time_unit="ms").dt.replace_time_zone("UTC").alias("timestamp"),
        )
        .select(["symbol", "market_id", "timestamp", "funding_rate", "raw_rate_pct", "direction"])
    )


def audit_symbol(u_row: dict, c_df: pl.DataFrame, f_df: pl.DataFrame) -> dict:
    bars_4h, f_rows = c_df.height, f_df.height
    if bars_4h > 0:
        first_ts, last_ts = c_df["timestamp"].min(), c_df["timestamp"].max()
        span_ms = int((last_ts - first_ts).total_seconds() * 1000)
        span_days = round(span_ms / 86_400_000.0, 1)
        expected_4h = (span_ms // STEP_4H_MS) + 1
        missing_4h = max(0, expected_4h - bars_4h)
        missing_pct = round(missing_4h / expected_4h * 100.0, 2) if expected_4h > 0 else 0.0
        zero_vol = c_df.filter((pl.col("volume") <= 0.0) | (pl.col("quote_volume") <= 0.0)).height
        nz = c_df.filter((pl.col("volume") > 0.0) & (pl.col("close") > 0.0) & (pl.col("quote_volume") > 0.0))
        vol_ratio = round(float(nz.select((pl.col("quote_volume") / (pl.col("close") * pl.col("volume"))).median()).item()), 3) if nz.height > 0 else None
    else:
        first_ts = last_ts = vol_ratio = None
        span_days = 0.0
        missing_4h = zero_vol = 0
        missing_pct = 100.0

    if f_rows > 0 and first_ts is not None and last_ts is not None:
        in_span_f = f_df.filter((pl.col("timestamp") >= first_ts) & (pl.col("timestamp") <= last_ts))
        expected_1h = int((last_ts - first_ts).total_seconds() // 3600) + 1
        funding_hit_pct = round(min(100.0, in_span_f.height / max(1, expected_1h) * 100.0), 1)
        recent_30d = f_df.sort("timestamp").tail(720)
        ann_funding_30d = round(float(recent_30d["funding_rate"].mean()) * 8760.0 * 100.0, 2)
        fr_abs_p50 = round(float(f_df["funding_rate"].abs().median()), 6)
        fr_min = round(float(f_df["funding_rate"].min()), 6)
        fr_max = round(float(f_df["funding_rate"].max()), 6)
    else:
        funding_hit_pct = 0.0
        ann_funding_30d = fr_abs_p50 = fr_min = fr_max = None

    cta_ready = bool(u_row.get("passed_filter", False) and bars_4h >= 360 and missing_pct <= 5.0 and funding_hit_pct >= 90.0)
    return {
        "market_id": int(u_row["market_id"]), "symbol": str(u_row["symbol"]),
        "vol24h_M": round(float(u_row["vol_24h_usd"]) / 1e6, 2), "oi_M": round(float(u_row["oi_usd"]) / 1e6, 2),
        "spread_bps": u_row.get("spread_bps"), "max_1k_slip_bps": u_row.get("max_1k_slip_bps"),
        "passed_ob": bool(u_row.get("passed_filter", False)), "bars_4h": bars_4h, "span_days": span_days,
        "first_utc": first_ts.strftime("%Y-%m-%d") if first_ts is not None else "N/A",
        "last_utc": last_ts.strftime("%Y-%m-%d") if last_ts is not None else "N/A",
        "missing_4h": missing_4h, "miss_%": missing_pct, "zero_vol": zero_vol, "vol_ratio": vol_ratio,
        "f_rows": f_rows, "f_hit_%": funding_hit_pct, "ann_fr30d_%": ann_funding_30d,
        "fr_abs_p50": fr_abs_p50, "fr_min": fr_min, "fr_max": fr_max, "cta_ready": cta_ready,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="分页拉取 Lighter 4H K 线与 1H 费率并生成 data_audit")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--include-failed", action="store_true")
    parser.add_argument("--symbols", type=str, default="")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    u_df = pl.read_parquet(DATA_DIR / "universe.parquet")
    if args.symbols.strip():
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        targets = u_df.filter(pl.col("symbol").str.to_uppercase().is_in(list(wanted)))
    elif args.include_failed:
        targets = u_df
    else:
        targets = u_df.filter(pl.col("passed_filter"))

    now_ms = int(time.time() * 1000)
    target_end_ms = align_floor(now_ms, STEP_4H_MS) - STEP_4H_MS
    target_start_ms = target_end_ms - args.days * 86_400_000
    audit_rows: list[dict] = []
    btc_sample_df: pl.DataFrame | None = None

    with LighterPublicClient() as api:
        for row in targets.to_dicts():
            sym, mid = str(row["symbol"]), int(row["market_id"])
            c_path, f_path = CANDLES_DIR / f"{safe_filename(sym)}.parquet", FUNDINGS_DIR / f"{safe_filename(sym)}.parquet"
            try:
                if args.skip_existing and c_path.exists() and f_path.exists():
                    c_df, f_df = pl.read_parquet(c_path), pl.read_parquet(f_path)
                else:
                    c_df = fetch_candles_4h(api, mid, sym, target_start_ms, target_end_ms)
                    f_df = fetch_fundings_1h(api, mid, sym, target_start_ms, target_end_ms)
                    atomic_write_parquet(c_df, c_path)
                    atomic_write_parquet(f_df, f_path)
            except WafBlockedError as exc:
                print(f"[STOP] {exc}")
                break
            if sym.upper() == "BTC" and f_df.height > 0:
                btc_sample_df = f_df.sort("timestamp").tail(3)
            audit_rows.append(audit_symbol(row, c_df, f_df))

    audit_df = pl.DataFrame(audit_rows).sort(["cta_ready", "vol24h_M"], descending=[True, True])
    atomic_write_parquet(audit_df, DATA_DIR / "data_audit.parquet")
    with pl.Config(tbl_cols=25, tbl_rows=60, tbl_width_chars=220):
        txt = f"=== LIGHTER CTA DATA AUDIT ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}) ===\n{audit_df}\n"
    if btc_sample_df is not None:
        with pl.Config(tbl_cols=10, tbl_width_chars=140):
            txt += f"\n=== BTC 最近 3 条资金费率原始还原抽检 ===\n{btc_sample_df}\n"
    (DATA_DIR / "audit_summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
