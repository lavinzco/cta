from __future__ import annotations

import argparse
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import polars as pl
from lighter_client import LighterPublicClient

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

NON_CRYPTO_SYMBOLS: frozenset[str] = frozenset({
    "USDT", "USDC", "DAI", "FDUSD", "USDE", "PYUSD", "TUSD",
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD", "USDKRW", "US10Y",
    "XAU", "XAG", "PAXG", "XPT", "XPD", "XCU", "WTI", "BRENTOIL", "NATGAS",
    "US500", "US100", "SPY", "QQQ", "IWM", "EWY", "TQQQ", "SOXL", "SOXS", "KORU", "TUR30",
    "AAPL", "AAOI", "AMD", "AMZN", "ARM", "ASML", "AVGO", "BE", "BMNR", "COIN",
    "CRCL", "CRWV", "DELL", "GEV", "GME", "GOOGL", "HOOD", "IBM", "INTC", "IREN",
    "LITE", "META", "MRNA", "MRVL", "MSFT", "MSTR", "MU", "NBIS", "NET", "NFLX",
    "NOW", "NVDA", "ORCL", "PLTR", "QCOM", "RKLB", "SNDK", "STRC", "TSLA", "TSM",
    "TTWO", "WDC", "WEN", "BB", "BOT",
    "TENCENT", "BABA", "XIAOMI", "SMIC", "KIOXIA", "SAMSUNGUSD", "SKHYNIXUSD", "SKHY", "HYUNDAIUSD", "ASELS",
    "OPENAI", "SPCX", "SHEIN", "ANT", "UNITREE", "ZHIPU", "MINIMAX", "CBRS", "CXMT",
    "STABLECOINX", "H100", "DRAM", "PURRDAT", "STONK",
})

NON_CRYPTO_REGEX = re.compile(
    r"^(USDT|USDC|DAI|FDUSD|USDE|PYUSD|TUSD|"
    r"EUR|GBP|AUD|NZD|USD(JPY|CHF|CAD|KRW)|XAU|XAG|WTI|US(500|100|10Y))([-_/]?USD[CT]?)?$",
    re.IGNORECASE,
)


def to_float(val: object, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def is_excluded_non_crypto(detail: dict) -> bool:
    sym = str(detail.get("symbol", "")).strip().upper()
    if not sym or sym in NON_CRYPTO_SYMBOLS or NON_CRYPTO_REGEX.match(sym):
        return True
    deployer = detail.get("market_deployer")
    if deployer is not None and str(deployer).lower() not in ("", "lighter"):
        return True
    return False


def simulate_market_impact(orders: list[dict], mid: float, notional_usd: float, ascending: bool) -> float | None:
    parsed = [
        (to_float(o.get("price")), to_float(o.get("remaining_base_amount")))
        for o in orders
        if to_float(o.get("price")) > 0.0 and to_float(o.get("remaining_base_amount")) > 0.0
    ]
    parsed.sort(key=lambda x: x[0], reverse=not ascending)
    rem_usd = notional_usd
    total_qty = total_cost = 0.0
    for px, qty in parsed:
        take_usd = min(rem_usd, px * qty)
        total_cost += take_usd
        total_qty += take_usd / px
        rem_usd -= take_usd
        if rem_usd <= 1e-6:
            break
    if rem_usd > 1.0 or total_qty <= 0.0 or mid <= 0.0:
        return None
    return abs(total_cost / total_qty - mid) / mid * 10_000.0


def calc_depth_within_bps(orders: list[dict], mid: float, bps: float = 20.0) -> float:
    total = 0.0
    for o in orders:
        px = to_float(o.get("price"))
        qty = to_float(o.get("remaining_base_amount"))
        if px > 0.0 and qty > 0.0 and abs(px - mid) / mid * 10_000.0 <= bps:
            total += px * qty
    return total


def atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="扫描 Lighter 纯加密永续标的池与盘口滑点")
    parser.add_argument("--top-n", type=int, default=45)
    parser.add_argument("--min-vol-usd", type=float, default=1_000_000.0)
    parser.add_argument("--notional-usd", type=float, default=1_000.0)
    parser.add_argument("--max-spread-bps", type=float, default=5.0)
    parser.add_argument("--max-slip-bps", type=float, default=8.0)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--round-gap-sec", type=float, default=10.0)
    args = parser.parse_args()

    scan_ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with LighterPublicClient() as api:
        resp = api.get("/api/v1/orderBookDetails", params={"filter": "perp"})
        details = resp.get("order_book_details") or []

        candidates: list[dict] = []
        for d in details:
            if is_excluded_non_crypto(d):
                continue
            status = str(d.get("status", "")).lower()
            last_px = to_float(d.get("last_trade_price"))
            vol_24h = to_float(d.get("daily_quote_token_volume"))
            oi_usd_one_sided = to_float(d.get("open_interest")) * last_px
            if status != "active" or last_px <= 0.0 or vol_24h < args.min_vol_usd:
                continue
            candidates.append({
                "symbol": str(d.get("symbol", "")).strip(),
                "market_id": int(d["market_id"]),
                "last_price": last_px,
                "vol_24h_usd": vol_24h,
                "oi_usd": oi_usd_one_sided,
                "min_base_amount": to_float(d.get("min_base_amount")),
                "min_quote_amount": to_float(d.get("min_quote_amount")),
                "size_decimals": int(d.get("supported_size_decimals", d.get("size_decimals", 0))),
                "price_decimals": int(d.get("supported_price_decimals", d.get("price_decimals", 0))),
            })

        candidates.sort(key=lambda x: x["vol_24h_usd"], reverse=True)
        candidates = candidates[: args.top_n]
        samples: dict[int, list[dict]] = {m["market_id"]: [] for m in candidates}

        for r_idx in range(1, args.rounds + 1):
            if r_idx > 1:
                time.sleep(args.round_gap_sec)
            for m in candidates:
                ob = api.get("/api/v1/orderBookOrders", params={"market_id": m["market_id"], "limit": 100})
                asks, bids = ob.get("asks") or [], ob.get("bids") or []
                ask_pxs = [to_float(x.get("price")) for x in asks if to_float(x.get("remaining_base_amount")) > 0]
                bid_pxs = [to_float(x.get("price")) for x in bids if to_float(x.get("remaining_base_amount")) > 0]
                if not ask_pxs or not bid_pxs:
                    continue
                best_ask, best_bid = min(ask_pxs), max(bid_pxs)
                if best_ask <= best_bid:
                    continue
                mid = (best_ask + best_bid) / 2.0
                samples[m["market_id"]].append({
                    "best_bid": best_bid,
                    "best_ask": best_ask,
                    "spread_bps": (best_ask - best_bid) / mid * 10_000.0,
                    "buy_slip": simulate_market_impact(asks, mid, args.notional_usd, ascending=True),
                    "sell_slip": simulate_market_impact(bids, mid, args.notional_usd, ascending=False),
                    "depth_20bps_usd": calc_depth_within_bps(asks, mid, 20.0) + calc_depth_within_bps(bids, mid, 20.0),
                })

        rows: list[dict] = []
        for m in candidates:
            recs = samples[m["market_id"]]
            if not recs:
                continue
            med_spread = round(median([x["spread_bps"] for x in recs]), 2)
            buys = [x["buy_slip"] for x in recs if x["buy_slip"] is not None]
            sells = [x["sell_slip"] for x in recs if x["sell_slip"] is not None]
            med_buy = round(median(buys), 2) if len(buys) == len(recs) else None
            med_sell = round(median(sells), 2) if len(sells) == len(recs) else None
            max_slip = max(med_buy, med_sell) if (med_buy is not None and med_sell is not None) else None
            passed = med_spread <= args.max_spread_bps and max_slip is not None and max_slip <= args.max_slip_bps
            rows.append({
                **m,
                "scan_time_utc": scan_ts_utc,
                "ob_rounds": len(recs),
                "best_bid": recs[-1]["best_bid"],
                "best_ask": recs[-1]["best_ask"],
                "spread_bps": med_spread,
                "buy_1k_slip_bps": med_buy,
                "sell_1k_slip_bps": med_sell,
                "max_1k_slip_bps": max_slip,
                "depth_20bps_usd": round(median([x["depth_20bps_usd"] for x in recs]), 0),
                "passed_filter": passed,
            })

    df = pl.DataFrame(rows).sort(["passed_filter", "vol_24h_usd"], descending=[True, True])
    out_path = DATA_DIR / "universe.parquet"
    atomic_write_parquet(df, out_path)
    print(f"扫描完成 -> {out_path} | 探测 {df.height}，通过 {df.filter(pl.col('passed_filter')).height}")


if __name__ == "__main__":
    main()
