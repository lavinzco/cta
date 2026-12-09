from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Literal

import httpx

from adapters.base import AccountState, BBO, Candle4H, MarketSpec, OrderResult
from config import RuntimeConfig, UniverseFilterConfig

logger = logging.getLogger("cta.lighter")

STEP_4H_MS = 4 * 3600 * 1000
STEP_1H_MS = 3600 * 1000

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


def _f(val: object, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _to_ms(ts: int) -> int:
    return ts * 1000 if ts < 10**11 else ts


def _is_non_crypto(detail: dict[str, Any]) -> bool:
    sym = str(detail.get("symbol", "")).strip().upper()
    if not sym or sym in NON_CRYPTO_SYMBOLS or NON_CRYPTO_REGEX.match(sym):
        return True
    deployer = detail.get("market_deployer")
    if deployer is not None and str(deployer).lower() not in ("", "lighter"):
        return True
    return False


def _sim_slip_bps(orders: list[dict[str, Any]], mid: float, notional_usd: float, asc: bool) -> float | None:
    parsed = [
        (_f(o.get("price")), _f(o.get("remaining_base_amount")))
        for o in orders
        if _f(o.get("price")) > 0 and _f(o.get("remaining_base_amount")) > 0
    ]
    parsed.sort(key=lambda x: x[0], reverse=not asc)
    rem, qty, cost = notional_usd, 0.0, 0.0
    for px, q in parsed:
        take = min(rem, px * q)
        cost += take
        qty += take / px
        rem -= take
        if rem <= 1e-6:
            break
    if rem > 1.0 or qty <= 0 or mid <= 0:
        return None
    return abs(cost / qty - mid) / mid * 10_000.0


class LighterAdapter:
    """Lighter 主网/测试网执行与行情适配器（严守 60 req/min 与官方 SDK 约束）。"""

    def __init__(self, rt: RuntimeConfig, ucfg: UniverseFilterConfig):
        self.rt = rt
        self.ucfg = ucfg
        self.base_url = (
            "https://testnet.zklighter.elliot.ai"
            if rt.network == "testnet"
            else "https://mainnet.zklighter.elliot.ai"
        )
        self._min_interval = 1.15
        self._last_req = 0.0
        self._lock = asyncio.Lock()
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=20.0,
            headers={
                "Accept": "application/json",
                "User-Agent": "lighter-cta-v12/1.0",
            },
        )
        self._api_client: Any = None
        self._account_api: Any = None
        self._signer: Any = None

    async def connect(self) -> None:
        if self.rt.lighter_account_index is not None:
            import lighter
            self._api_client = lighter.ApiClient(
                configuration=lighter.Configuration(host=self.base_url)
            )
            self._account_api = lighter.AccountApi(self._api_client)
            logger.info("已初始化 Lighter AccountApi (network=%s, account_index=%s)", self.rt.network, self.rt.lighter_account_index)

        if not self.rt.dry_run:
            import lighter
            self._signer = lighter.SignerClient(
                url=self.base_url,
                account_index=int(self.rt.lighter_account_index),
                api_private_keys={int(self.rt.lighter_api_key_index): self.rt.lighter_api_private_key},
            )
            err = self._signer.check_client()
            if err is not None:
                raise RuntimeError(f"Lighter SignerClient.check_client() 失败: {err}")
            logger.info("Lighter SignerClient 实盘签名自检通过 (api_key_index=%s)", self.rt.lighter_api_key_index)

    async def close(self) -> None:
        await self._http.aclose()
        if self._signer is not None:
            try:
                await self._signer.close()
            except Exception:
                pass
        if self._api_client is not None:
            try:
                await self._api_client.close()
            except Exception:
                pass

    async def _get(self, path: str, params: dict[str, Any] | None = None, max_retries: int = 5) -> dict[str, Any]:
        waf_hits = 0
        for attempt in range(max_retries):
            async with self._lock:
                wait_gap = self._min_interval - (time.monotonic() - self._last_req)
                if wait_gap > 0:
                    await asyncio.sleep(wait_gap)
                self._last_req = time.monotonic()
                resp = await self._http.get(path, params=params)

            code = resp.status_code
            if code == 405:
                waf_hits += 1
                if waf_hits >= 3:
                    raise RuntimeError(f"连续 {waf_hits} 次触发 CloudFront 405 WAF: {path}")
                cd = 60.0 * waf_hits
                logger.warning("HTTP 405 WAF on %s，冷却 %.0fs...", path, cd)
                await asyncio.sleep(cd)
                continue
            if code == 429 or code >= 500:
                cd = min(45.0, 2.5 ** (attempt + 1))
                logger.warning("HTTP %d on %s，%.1fs 后重试...", code, path, cd)
                await asyncio.sleep(cd)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"GET {path} 重试耗尽")

    async def _fetch_all_perp_details(self) -> list[dict[str, Any]]:
        resp = await self._get("/api/v1/orderBookDetails", params={"filter": "perp"})
        return resp.get("order_book_details") or []

    async def discover_universe(self) -> list[MarketSpec]:
        details = await self._fetch_all_perp_details()
        cands: list[dict[str, Any]] = []
        for d in details:
            if _is_non_crypto(d):
                continue
            if str(d.get("status", "")).lower() != "active":
                continue
            vol = _f(d.get("daily_quote_token_volume"))
            px = _f(d.get("last_trade_price"))
            if px <= 0 or vol < self.ucfg.min_vol_24h_usd:
                continue
            cands.append(d)

        cands.sort(key=lambda x: _f(x.get("daily_quote_token_volume")), reverse=True)
        cands = cands[: self.ucfg.top_n_scan]

        now_ms = int(time.time() * 1000)
        check_old_end = ((now_ms // STEP_4H_MS) * STEP_4H_MS) - self.ucfg.min_listing_days * 86_400_000
        check_old_start = check_old_end - 6 * STEP_4H_MS

        passed: list[MarketSpec] = []
        for d in cands:
            sym = str(d["symbol"]).strip()
            mid_id = int(d["market_id"])
            ob = await self._get("/api/v1/orderBookOrders", params={"market_id": mid_id, "limit": 100})
            asks = ob.get("asks") or []
            bids = ob.get("bids") or []
            a_pxs = [_f(x.get("price")) for x in asks if _f(x.get("remaining_base_amount")) > 0]
            b_pxs = [_f(x.get("price")) for x in bids if _f(x.get("remaining_base_amount")) > 0]
            if not a_pxs or not b_pxs:
                continue
            best_ask, best_bid = min(a_pxs), max(b_pxs)
            if best_ask <= best_bid:
                continue
            mid = 0.5 * (best_ask + best_bid)
            spread_bps = (best_ask - best_bid) / mid * 10_000.0
            if spread_bps > self.ucfg.max_spread_bps:
                continue

            b_slip = _sim_slip_bps(asks, mid, self.ucfg.probe_notional_usd, asc=True)
            s_slip = _sim_slip_bps(bids, mid, self.ucfg.probe_notional_usd, asc=False)
            if b_slip is None or s_slip is None or max(b_slip, s_slip) > self.ucfg.max_slip_bps:
                continue

            old_c = await self._get(
                "/api/v1/candles",
                params={
                    "market_id": mid_id,
                    "resolution": "4h",
                    "start_timestamp": check_old_start,
                    "end_timestamp": check_old_end,
                    "count_back": 6,
                },
            )
            old_batch = old_c.get("c") or old_c.get("candlesticks") or old_c.get("candles") or []
            if not old_batch and self.rt.network == "mainnet":
                logger.info("剔除上市不足 %d 天标的: %s", self.ucfg.min_listing_days, sym)
                continue

            passed.append(
                MarketSpec(
                    symbol=sym,
                    market_id=mid_id,
                    vol_24h_usd=_f(d.get("daily_quote_token_volume")),
                    spread_bps=round(spread_bps, 2),
                    max_1k_slip_bps=round(max(b_slip, s_slip), 2),
                    size_decimals=int(d.get("supported_size_decimals", d.get("size_decimals", 0))),
                    price_decimals=int(d.get("supported_price_decimals", d.get("price_decimals", 0))),
                    min_base_amount=_f(d.get("min_base_amount")),
                    min_quote_amount=_f(d.get("min_quote_amount")),
                )
            )
        logger.info("标的池刷新完成: 合格加密永续 %d 个 -> %s", len(passed), [x.symbol for x in passed])
        return passed

    async def fetch_market_specs_by_symbols(self, symbols: list[str]) -> dict[str, MarketSpec]:
        wanted = {s.upper() for s in symbols}
        details = await self._fetch_all_perp_details()
        out: dict[str, MarketSpec] = {}
        for d in details:
            sym = str(d.get("symbol", "")).strip()
            if sym.upper() in wanted:
                out[sym] = MarketSpec(
                    symbol=sym,
                    market_id=int(d["market_id"]),
                    vol_24h_usd=_f(d.get("daily_quote_token_volume")),
                    spread_bps=0.0,
                    max_1k_slip_bps=0.0,
                    size_decimals=int(d.get("supported_size_decimals", d.get("size_decimals", 0))),
                    price_decimals=int(d.get("supported_price_decimals", d.get("price_decimals", 0))),
                    min_base_amount=_f(d.get("min_base_amount")),
                    min_quote_amount=_f(d.get("min_quote_amount")),
                )
        return out

    async def fetch_closed_candles_4h(
        self, spec: MarketSpec, end_closed_ts_ms: int, limit: int = 150
    ) -> list[Candle4H]:
        start_ms = end_closed_ts_ms - (limit + 5) * STEP_4H_MS
        resp = await self._get(
            "/api/v1/candles",
            params={
                "market_id": spec.market_id,
                "resolution": "4h",
                "start_timestamp": start_ms,
                "end_timestamp": end_closed_ts_ms + STEP_4H_MS - 1,
                "count_back": min(500, limit + 10),
            },
        )
        batch = resp.get("c") or resp.get("candlesticks") or resp.get("candles") or []
        by_ts: dict[int, Candle4H] = {}
        for x in batch:
            raw_t = x.get("t", x.get("timestamp"))
            if raw_t is None:
                continue
            ts = (_to_ms(int(raw_t)) // STEP_4H_MS) * STEP_4H_MS
            if ts > end_closed_ts_ms:
                continue
            by_ts[ts] = Candle4H(
                ts_ms=ts,
                open=_f(x.get("o", x.get("open"))),
                high=_f(x.get("h", x.get("high"))),
                low=_f(x.get("l", x.get("low"))),
                close=_f(x.get("c", x.get("close"))),
                volume=_f(x.get("v", x.get("volume", x.get("volume0")))),
            )
        return [by_ts[k] for k in sorted(by_ts.keys())][-limit:]

    async def fetch_funding_means(self, spec: MarketSpec, end_ts_ms: int) -> tuple[float, float]:
        end_h = (end_ts_ms // STEP_1H_MS) * STEP_1H_MS
        start_h = end_h - 24 * STEP_1H_MS
        resp = await self._get(
            "/api/v1/fundings",
            params={
                "market_id": spec.market_id,
                "resolution": "1h",
                "start_timestamp": start_h,
                "end_timestamp": end_h,
                "count_back": 30,
            },
        )
        batch = resp.get("fundings") or []
        signed: list[tuple[int, float]] = []
        for x in batch:
            raw_t = x.get("timestamp", x.get("t"))
            if raw_t is None:
                continue
            ts = _to_ms(int(raw_t))
            if ts > end_ts_ms:
                continue
            rate_pct = abs(_f(x.get("rate")))
            direction = str(x.get("direction", "long")).strip().lower()
            sign = -1.0 if direction == "short" else 1.0
            signed.append((ts, sign * (rate_pct / 100.0)))
        if not signed:
            return 0.0, 0.0
        signed.sort(key=lambda r: r[0])
        vals = [v for _, v in signed]
        fr_4h = sum(vals[-4:]) / min(4, len(vals))
        fr_24h = sum(vals[-24:]) / min(24, len(vals))
        return fr_4h, fr_24h

    async def fetch_bbo(self, spec: MarketSpec) -> BBO | None:
        ob = await self._get("/api/v1/orderBookOrders", params={"market_id": spec.market_id, "limit": 20})
        a_pxs = [_f(x.get("price")) for x in (ob.get("asks") or []) if _f(x.get("remaining_base_amount")) > 0]
        b_pxs = [_f(x.get("price")) for x in (ob.get("bids") or []) if _f(x.get("remaining_base_amount")) > 0]
        if not a_pxs or not b_pxs:
            return None
        best_ask, best_bid = min(a_pxs), max(b_pxs)
        return BBO(best_bid=best_bid, best_ask=best_ask) if best_ask > best_bid else None

    async def get_account_state(
        self, id_to_symbol: dict[int, str], fallback_positions: dict[str, float]
    ) -> AccountState:
        if self._account_api is None:
            return AccountState(
                equity_usd=self.rt.paper_equity_usd,
                positions=dict(fallback_positions),
                is_paper=True,
            )

        resp = await self._account_api.account(by="index", value=str(self.rt.lighter_account_index))
        accounts = getattr(resp, "accounts", None) or []
        if not accounts:
            raise RuntimeError(f"Lighter AccountApi 未返回账户: index={self.rt.lighter_account_index}")

        acct = accounts[0]
        positions_raw = getattr(acct, "positions", None) or []
        positions: dict[str, float] = {}
        unrl_sum = 0.0
        for p in positions_raw:
            mid_id = int(getattr(p, "market_id", -1))
            sz = abs(_f(getattr(p, "position", 0.0)))
            unrl_sum += _f(getattr(p, "unrealized_pnl", 0.0))
            if sz <= 1e-12:
                continue
            sign = 1.0 if int(getattr(p, "sign", 1)) >= 0 else -1.0
            sym = id_to_symbol.get(mid_id, str(getattr(p, "symbol", f"MKT_{mid_id}")))
            positions[sym] = sign * sz

        tav = _f(getattr(acct, "total_asset_value", 0.0))
        if tav <= 0.0:
            tav = _f(getattr(acct, "collateral", 0.0)) + unrl_sum
        return AccountState(equity_usd=max(0.0, tav), positions=positions, is_paper=False)

    async def place_ioc_order(
        self,
        spec: MarketSpec,
        side: Literal["BUY", "SELL"],
        qty: float,
        limit_px: float,
        reduce_only: bool,
        client_order_index: int,
    ) -> OrderResult:
        if self.rt.dry_run:
            return OrderResult(ok=True, status="DRY_RUN", detail=f"dry-run {side} {qty} {spec.symbol} @ {limit_px}")

        if self._signer is None:
            raise RuntimeError("SignerClient 未初始化，拒绝下单")

        base_int = int(round(qty * (10 ** spec.size_decimals)))
        price_int = int(round(limit_px * (10 ** spec.price_decimals)))
        if base_int <= 0 or price_int <= 0:
            return OrderResult(ok=False, status="ERROR", detail=f"invalid scaled ints base={base_int} px={price_int}")

        try:
            tx, resp, err = await self._signer.create_order(
                market_index=spec.market_id,
                client_order_index=client_order_index,
                base_amount=base_int,
                price=price_int,
                is_ask=(side == "SELL"),
                order_type=self._signer.ORDER_TYPE_MARKET,
                time_in_force=self._signer.ORDER_TIME_IN_FORCE_IMMEDIATE_OR_CANCEL,
                reduce_only=reduce_only,
                trigger_price=0,
                order_expiry=self._signer.DEFAULT_IOC_EXPIRY,
            )
            if err is not None:
                return OrderResult(ok=False, status="ERROR", detail=f"sdk_err={err}")
            tx_hash = getattr(resp, "tx_hash", None) or str(resp)[:160]
            return OrderResult(ok=True, status="SUBMITTED", detail=f"tx={tx_hash}")
        except Exception as exc:
            return OrderResult(ok=False, status="ERROR", detail=f"exc={exc}")
